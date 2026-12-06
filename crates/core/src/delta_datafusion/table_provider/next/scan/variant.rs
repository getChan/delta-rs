//! Convert per-file Variant storage to the binary representation expected by Kernel.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, FixedSizeListArray, LargeListArray, ListArray, MapArray, RecordBatch,
    StructArray, make_array,
};
use arrow::buffer::NullBuffer;
use arrow::compute::cast;
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::{
    Result, internal_err,
    tree_node::{Transformed, TransformedResult, TreeNode},
};
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::PhysicalExpr;
use datafusion_physical_expr_adapter::{
    DefaultPhysicalExprAdapterFactory, PhysicalExprAdapter, PhysicalExprAdapterFactory,
};
use parquet::variant::{VariantArray, VariantType, unshred_variant};

/// File schemas carry the Parquet VARIANT extension marker. Use that marker,
/// rather than guessing from struct child names, to identify Variant storage.
#[derive(Debug)]
pub(super) struct VariantSchemaAdapter {
    adapter: Arc<dyn PhysicalExprAdapter>,
    columns: HashMap<usize, (FieldRef, FieldRef)>,
}

impl VariantSchemaAdapter {
    pub(super) fn create(
        logical: SchemaRef,
        physical: SchemaRef,
    ) -> Result<Arc<dyn PhysicalExprAdapter>> {
        let mut columns = HashMap::new();
        let fields = physical
            .fields()
            .iter()
            .enumerate()
            .map(|(i, field)| {
                let Ok(target) = logical.field_with_name(field.name()) else {
                    return Ok(field.clone());
                };
                let normalized = Arc::new(normalize_field(field, target)?);
                if normalized != *field {
                    columns.insert(i, (field.clone(), normalized.clone()));
                }
                Ok(normalized)
            })
            .collect::<Result<Vec<_>>>()?;
        if columns.is_empty() {
            return DefaultPhysicalExprAdapterFactory.create(logical, physical);
        }
        let normalized = Arc::new(Schema::new_with_metadata(
            fields,
            physical.metadata().clone(),
        ));
        Ok(Arc::new(Self {
            adapter: DefaultPhysicalExprAdapterFactory.create(logical, normalized)?,
            columns,
        }))
    }
}

impl PhysicalExprAdapter for VariantSchemaAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        // First adapt indices and ordinary schema evolution against the normalized
        // schema. Then place normalization at the physical column boundary, before
        // any struct cast can project away typed_value.
        self.adapter
            .rewrite(expr)?
            .transform(|expr| {
                if let Some(column) = expr.downcast_ref::<Column>()
                    && let Some((source, target)) = self.columns.get(&column.index())
                {
                    return Ok(Transformed::yes(Arc::new(NormalizeVariantExpr {
                        input: expr,
                        source: source.clone(),
                        target: target.clone(),
                    })
                        as Arc<dyn PhysicalExpr>));
                }
                Ok(Transformed::no(expr))
            })
            .data()
    }
}

fn normalize_field(source: &Field, target: &Field) -> Result<Field> {
    if source.has_valid_extension_type::<VariantType>() {
        // Kernel's Variant storage type is canonical metadata/value. Never use
        // the table's two-field schema to read a shredded file directly.
        return Ok(source
            .clone()
            .with_data_type(target.data_type().clone())
            .with_metadata(target.metadata().clone()));
    }
    let data_type = match (source.data_type(), target.data_type()) {
        (DataType::Struct(fields), DataType::Struct(targets)) => DataType::Struct(
            fields
                .iter()
                .map(
                    |field| match targets.iter().find(|target| target.name() == field.name()) {
                        Some(target) => normalize_field(field, target).map(Arc::new),
                        None => Ok(field.clone()),
                    },
                )
                .collect::<Result<_>>()?,
        ),
        (DataType::List(field), DataType::List(target)) => {
            DataType::List(Arc::new(normalize_field(field, target)?))
        }
        (DataType::LargeList(field), DataType::LargeList(target)) => {
            DataType::LargeList(Arc::new(normalize_field(field, target)?))
        }
        (DataType::FixedSizeList(field, n), DataType::FixedSizeList(target, _)) => {
            DataType::FixedSizeList(Arc::new(normalize_field(field, target)?), *n)
        }
        (DataType::Map(field, sorted), DataType::Map(target, _)) => {
            DataType::Map(Arc::new(normalize_field(field, target)?), *sorted)
        }
        _ => source.data_type().clone(),
    };
    Ok(source.clone().with_data_type(data_type))
}

fn normalize_array(input: &ArrayRef, source: &Field, target: &Field) -> Result<ArrayRef> {
    if source == target {
        return Ok(input.clone());
    }
    if source.has_valid_extension_type::<VariantType>() {
        let variants = VariantArray::try_new(input.as_ref())?;
        let binary: ArrayRef = Arc::new(unshred_variant(&variants)?.into_inner());
        return Ok(cast(&binary, target.data_type())?);
    }
    Ok(match (source.data_type(), target.data_type()) {
        (DataType::Struct(sources), DataType::Struct(targets)) => {
            let array = input.as_struct();
            let columns = array
                .columns()
                .iter()
                .zip(sources)
                .zip(targets)
                .map(|((child, source), target)| {
                    // Values beneath a null parent are undefined. Mask them before
                    // decoding a nested Variant, rather than inspecting its payload.
                    let child = if source != target && array.null_count() > 0 {
                        make_array(
                            child
                                .to_data()
                                .into_builder()
                                .nulls(NullBuffer::union(child.nulls(), array.nulls()))
                                .build()?,
                        )
                    } else {
                        child.clone()
                    };
                    normalize_array(&child, source, target)
                })
                .collect::<Result<_>>()?;
            Arc::new(StructArray::try_new(
                targets.clone(),
                columns,
                array.nulls().cloned(),
            )?)
        }
        (DataType::List(source), DataType::List(target)) => {
            let array = input.as_list::<i32>();
            Arc::new(ListArray::try_new(
                target.clone(),
                array.offsets().clone(),
                normalize_array(array.values(), source, target)?,
                array.nulls().cloned(),
            )?)
        }
        (DataType::LargeList(source), DataType::LargeList(target)) => {
            let array = input.as_list::<i64>();
            Arc::new(LargeListArray::try_new(
                target.clone(),
                array.offsets().clone(),
                normalize_array(array.values(), source, target)?,
                array.nulls().cloned(),
            )?)
        }
        (DataType::FixedSizeList(source, n), DataType::FixedSizeList(target, _)) => {
            let array = input.as_fixed_size_list();
            Arc::new(FixedSizeListArray::try_new(
                target.clone(),
                *n,
                normalize_array(array.values(), source, target)?,
                array.nulls().cloned(),
            )?)
        }
        (DataType::Map(source, _), DataType::Map(target, sorted)) => {
            let array = input.as_map();
            let entries: ArrayRef = Arc::new(array.entries().clone());
            let entries = normalize_array(&entries, source, target)?;
            Arc::new(MapArray::try_new(
                target.clone(),
                array.offsets().clone(),
                entries.as_struct().clone(),
                array.nulls().cloned(),
                *sorted,
            )?)
        }
        _ => {
            return internal_err!(
                "unexpected Variant normalization from {} to {}",
                source.data_type(),
                target.data_type()
            );
        }
    })
}

#[derive(Debug, Eq)]
struct NormalizeVariantExpr {
    input: Arc<dyn PhysicalExpr>,
    source: FieldRef,
    target: FieldRef,
}

impl PartialEq for NormalizeVariantExpr {
    fn eq(&self, other: &Self) -> bool {
        self.input.as_ref() == other.input.as_ref()
            && self.source == other.source
            && self.target == other.target
    }
}
impl Hash for NormalizeVariantExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.input.as_ref().hash(state);
        self.source.hash(state);
        self.target.hash(state);
    }
}
impl fmt::Display for NormalizeVariantExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unshred_variant({})", self.input)
    }
}
impl PhysicalExpr for NormalizeVariantExpr {
    fn data_type(&self, _schema: &Schema) -> Result<DataType> {
        Ok(self.target.data_type().clone())
    }
    fn nullable(&self, _schema: &Schema) -> Result<bool> {
        Ok(self.target.is_nullable())
    }
    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let input = self.input.evaluate(batch)?.into_array(batch.num_rows())?;
        Ok(ColumnarValue::Array(normalize_array(
            &input,
            &self.source,
            &self.target,
        )?))
    }
    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.input]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [input]: [Arc<dyn PhysicalExpr>; 1] = children.try_into().map_err(|_| {
            datafusion::common::internal_datafusion_err!("Variant normalization expects one child")
        })?;
        Ok(Arc::new(Self {
            input,
            source: self.source.clone(),
            target: self.target.clone(),
        }))
    }
    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        Array as _, ArrayRef, AsArray as _, BinaryArray, Int32Array, MapArray, RecordBatch,
        StringArray, StructArray,
    };
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::compute::cast;
    use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef};
    use datafusion::physical_expr::expressions::Column;
    use datafusion_physical_expr_adapter::PhysicalExprAdapterFactory as _;
    use parquet::variant::{
        ShreddedSchemaBuilder, Variant, VariantArray, VariantArrayBuilder, VariantBuilderExt as _,
        VariantType, shred_variant,
    };

    use super::super::expr_adapter::DeltaPhysicalExprAdapterFactory;

    /// The table's type for a Variant: unshredded binary storage.
    fn variant_type() -> DataType {
        DataType::Struct(Fields::from(vec![
            Field::new("metadata", DataType::Binary, false),
            Field::new("value", DataType::Binary, false),
        ]))
    }

    /// `{"id": <id>}` objects, or a SQL NULL for `None`, shredded on `id` as Int64.
    fn shredded(ids: &[Option<i64>]) -> VariantArray {
        let mut builder = VariantArrayBuilder::new(ids.len());
        for id in ids {
            match id {
                Some(id) => builder.new_object().with_field("id", *id).finish(),
                None => builder.append_null(),
            }
        }
        let shredding = ShreddedSchemaBuilder::new()
            .with_path("id", &DataType::Int64)
            .unwrap()
            .build();
        shred_variant(&builder.build(), &shredding).unwrap()
    }

    /// A file field holding `variants`, annotated as Variant the way the Parquet reader does it.
    fn file_field(name: &str, variants: &VariantArray) -> Field {
        Field::new(name, variants.inner().data_type().clone(), true)
            .with_extension_type(VariantType)
    }

    fn ids(array: &ArrayRef) -> Vec<Option<i64>> {
        let variants = VariantArray::try_new(array.as_ref()).unwrap();
        (0..variants.len())
            .map(|row| {
                variants.is_valid(row).then(|| {
                    match variants.value(row).as_object().unwrap().get("id").unwrap() {
                        Variant::Int64(id) => id,
                        other => panic!("expected an Int64 id, got {other:?}"),
                    }
                })
            })
            .collect()
    }

    /// Reads column `index` of `logical` from `batch` through the scan's adapter.
    fn read(logical: SchemaRef, batch: &RecordBatch, index: usize) -> ArrayRef {
        let column = Arc::new(Column::new(logical.field(index).name(), index));
        DeltaPhysicalExprAdapterFactory
            .create(logical, batch.schema())
            .unwrap()
            .rewrite(column)
            .unwrap()
            .evaluate(batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap()
    }

    #[test]
    fn shredded_variant_reads_as_unshredded() {
        let variants = shredded(&[Some(1), None, Some(2)]);
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![file_field("body", &variants)])),
            vec![ArrayRef::from(variants)],
        )
        .unwrap();
        let logical = Arc::new(Schema::new(vec![Field::new("body", variant_type(), true)]));

        assert_eq!(ids(&read(logical, &batch, 0)), [Some(1), None, Some(2)]);
    }

    #[test]
    fn unannotated_struct_with_variant_field_names_is_not_decoded() {
        let fields = Fields::from(vec![
            Field::new("metadata", DataType::Binary, false),
            Field::new("value", DataType::Binary, false),
            Field::new("typed_value", DataType::Int32, true),
        ]);
        let array = StructArray::try_new(
            fields.clone(),
            vec![
                Arc::new(BinaryArray::from_vec(vec![b"not variant metadata"])),
                Arc::new(BinaryArray::from_vec(vec![b"keep"])),
                Arc::new(Int32Array::from(vec![1])),
            ],
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "body",
                DataType::Struct(fields.clone()),
                true,
            )])),
            vec![Arc::new(array)],
        )
        .unwrap();
        let logical = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::Struct(fields.iter().take(2).cloned().collect()),
            true,
        )]));

        let body = read(logical, &batch, 0);

        assert_eq!(
            body.as_struct().column(1).as_binary::<i32>().value(0),
            b"keep"
        );
    }

    #[test]
    fn shredded_map_value_reads_with_other_entry_names() {
        let variants = shredded(&[Some(1), Some(2)]);
        let file_entries = Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            file_field("values", &variants),
        ]);
        let entries = StructArray::try_new(
            file_entries.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b"])),
                ArrayRef::from(variants),
            ],
            None,
        )
        .unwrap();
        let entries_field = Arc::new(Field::new("entries", DataType::Struct(file_entries), false));
        let map = MapArray::try_new(
            Arc::clone(&entries_field),
            OffsetBuffer::from_lengths([2]),
            entries,
            None,
            false,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "tags",
                map.data_type().clone(),
                true,
            )])),
            vec![Arc::new(map)],
        )
        .unwrap();
        let logical_entries = Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", variant_type(), true),
        ]);
        let logical = Arc::new(Schema::new(vec![Field::new(
            "tags",
            DataType::Map(
                Arc::new(Field::new(
                    "key_value",
                    DataType::Struct(logical_entries),
                    false,
                )),
                false,
            ),
            true,
        )]));

        let tags = read(logical, &batch, 0);

        assert_eq!(ids(tags.as_map().entries().column(1)), [Some(1), Some(2)]);
    }

    #[test]
    fn null_parent_masks_undefined_variant_payload() {
        let variants = shredded(&[Some(1)]);
        // Bytes that do not decode as Variant metadata, beneath a null parent.
        let garbage = StructArray::try_new(
            variants.inner().fields().clone(),
            variants
                .inner()
                .columns()
                .iter()
                .enumerate()
                .map(
                    |(index, column)| match variants.inner().fields()[index].name().as_str() {
                        "metadata" => cast(
                            &BinaryArray::from_vec(vec![b"" as &[u8]]),
                            column.data_type(),
                        )
                        .unwrap(),
                        _ => Arc::clone(column),
                    },
                )
                .collect(),
            None,
        )
        .unwrap();
        let child = file_field("v", &variants);
        let parent_fields = Fields::from(vec![child]);
        let parent = StructArray::try_new(
            parent_fields.clone(),
            vec![Arc::new(garbage)],
            Some(NullBuffer::from(vec![false])),
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "parent",
                DataType::Struct(parent_fields),
                true,
            )])),
            vec![Arc::new(parent)],
        )
        .unwrap();
        let logical = Arc::new(Schema::new(vec![Field::new(
            "parent",
            DataType::Struct(vec![Field::new("v", variant_type(), true)].into()),
            true,
        )]));

        let parent = read(logical, &batch, 0);

        assert_eq!(parent.null_count(), 1);
        assert_eq!(parent.as_struct().column(0).null_count(), 1);
    }
}
