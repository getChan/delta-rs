//! Reads shredded Variant columns as the unshredded `{metadata, value}` storage the kernel expects.
//!
//! A Parquet file may store a Variant shredded: `{metadata, value, typed_value}`, where values that
//! fit `typed_value` are removed from `value`. The table schema only knows the unshredded
//! `{metadata, value}`, and DataFusion's struct cast matches fields by name, so a plain cast would
//! drop `typed_value` and lose those values.
//!
//! [`VariantSchemaAdapter`] gives the inner adapter a file schema in which every shredded Variant
//! already has the unshredded type, so the inner adapter matches columns and casts as for any other
//! file. It then wraps each column that holds a shredded Variant in [`UnshredVariant`], below every
//! cast, which unshreds the rows read from the file into that type.
//!
//! Shredded Variants are found by the Parquet `VARIANT` annotation, which the reader exposes as the
//! [`VariantType`] extension type. A struct without it is never decoded, whatever its field names.
//! The normalized type is derived from the file field alone. The field keeps its name and metadata,
//! including its field id, so the inner adapter matches it exactly as it would match the file.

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
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TransformedResult as _, TreeNode as _};
use datafusion::common::{Result, internal_datafusion_err, internal_err};
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::PhysicalExpr;
use datafusion_physical_expr_adapter::PhysicalExprAdapter;
use parquet::variant::{VariantArray, VariantType, unshred_variant};

/// A [`PhysicalExprAdapter`] that unshreds the shredded Variants of one file, then runs the inner
/// adapter.
#[derive(Debug)]
pub(super) struct VariantSchemaAdapter {
    inner: Arc<dyn PhysicalExprAdapter>,
    /// The file fields that hold a shredded Variant, by column index in the file schema, with the
    /// field each one is read as.
    columns: HashMap<usize, (FieldRef, FieldRef)>,
}

impl VariantSchemaAdapter {
    /// Wraps the adapter `inner` builds for `logical` and the file schema with every shredded
    /// Variant unshredded, or returns the adapter `inner` builds for the file schema itself if the
    /// file holds no shredded Variant.
    pub(super) fn create(
        logical: SchemaRef,
        physical: SchemaRef,
        inner: impl FnOnce(SchemaRef, SchemaRef) -> Result<Arc<dyn PhysicalExprAdapter>>,
    ) -> Result<Arc<dyn PhysicalExprAdapter>> {
        let columns: HashMap<_, _> = physical
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(index, field)| {
                let unshredded = unshredded_field(field)?;
                Some((index, (Arc::clone(field), Arc::new(unshredded))))
            })
            .collect();
        if columns.is_empty() {
            return inner(logical, physical);
        }
        let fields: Fields = physical
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| match columns.get(&index) {
                Some((_, unshredded)) => Arc::clone(unshredded),
                None => Arc::clone(field),
            })
            .collect();
        let unshredded = Arc::new(Schema::new_with_metadata(
            fields,
            physical.metadata().clone(),
        ));
        Ok(Arc::new(Self {
            inner: inner(logical, unshredded)?,
            columns,
        }))
    }
}

impl PhysicalExprAdapter for VariantSchemaAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        // The inner adapter resolves columns against the unshredded file schema, so every column
        // it leaves refers to the file by index. Unshredding goes directly on those columns, below
        // the casts the inner adapter adds.
        self.inner
            .rewrite(expr)?
            .transform(|expr| {
                let Some((file, unshredded)) = expr
                    .downcast_ref::<Column>()
                    .and_then(|column| self.columns.get(&column.index()))
                else {
                    return Ok(Transformed::no(expr));
                };
                Ok(Transformed::yes(Arc::new(UnshredVariant::new(
                    expr,
                    Arc::clone(file),
                    Arc::clone(unshredded),
                )) as _))
            })
            .data()
    }
}

/// `field` with every shredded Variant in it given the unshredded type, or `None` if it holds no
/// shredded Variant.
fn unshredded_field(field: &Field) -> Option<Field> {
    let data_type = if field.has_valid_extension_type::<VariantType>() {
        unshredded_variant_type(field.data_type())?
    } else {
        match field.data_type() {
            DataType::Struct(fields) => DataType::Struct(unshredded_fields(fields)?),
            DataType::List(element) => DataType::List(Arc::new(unshredded_field(element)?)),
            DataType::LargeList(element) => {
                DataType::LargeList(Arc::new(unshredded_field(element)?))
            }
            DataType::FixedSizeList(element, size) => {
                DataType::FixedSizeList(Arc::new(unshredded_field(element)?), *size)
            }
            DataType::Map(entries, sorted) => {
                DataType::Map(Arc::new(unshredded_field(entries)?), *sorted)
            }
            _ => return None,
        }
    };
    Some(field.clone().with_data_type(data_type))
}

/// `fields` with every shredded Variant in them unshredded, or `None` if none is shredded.
fn unshredded_fields(fields: &Fields) -> Option<Fields> {
    let unshredded: Vec<_> = fields.iter().map(|field| unshredded_field(field)).collect();
    if unshredded.iter().all(Option::is_none) {
        return None;
    }
    Some(
        fields
            .iter()
            .zip(unshredded)
            .map(|(field, unshredded)| unshredded.map_or_else(|| Arc::clone(field), Arc::new))
            .collect(),
    )
}

/// The unshredded type of a Variant stored as `data_type`, or `None` if it is not shredded.
///
/// `metadata` keeps its file type. `value` keeps its file type too, or is binary if the file
/// omits it, and is nullable: a shredded file may leave it null where `typed_value` holds the value.
fn unshredded_variant_type(data_type: &DataType) -> Option<DataType> {
    let DataType::Struct(fields) = data_type else {
        return None;
    };
    fields.find("typed_value")?;
    let (_, metadata) = fields.find("metadata")?;
    let value = fields.find("value").map_or_else(
        || Field::new("value", DataType::Binary, true),
        |(_, value)| value.as_ref().clone().with_nullable(true),
    );
    Some(DataType::Struct(Fields::from(vec![
        Arc::clone(metadata),
        Arc::new(value),
    ])))
}

/// `array`, read from the file as `file`, with every shredded Variant in it unshredded to its type
/// in `unshredded`.
fn unshred_array(array: &ArrayRef, file: &Field, unshredded: &Field) -> Result<ArrayRef> {
    if file == unshredded {
        return Ok(Arc::clone(array));
    }
    if file.has_valid_extension_type::<VariantType>() {
        let DataType::Struct(fields) = unshredded.data_type() else {
            return internal_err!("unshredded Variant must be a struct, got {unshredded}");
        };
        let variants = unshred_variant(&VariantArray::try_new(array.as_ref())?)?.into_inner();
        let columns = fields
            .iter()
            .map(|field| {
                let column = variants.column_by_name(field.name()).ok_or_else(|| {
                    internal_datafusion_err!("unshredded Variant has no {} field", field.name())
                })?;
                Ok(cast(column, field.data_type())?)
            })
            .collect::<Result<_>>()?;
        return Ok(Arc::new(StructArray::try_new(
            fields.clone(),
            columns,
            variants.nulls().cloned(),
        )?));
    }
    Ok(match (file.data_type(), unshredded.data_type()) {
        (DataType::Struct(files), DataType::Struct(unshredded_children)) => {
            let array = array.as_struct();
            let columns = array
                .columns()
                .iter()
                .zip(files.iter().zip(unshredded_children))
                .map(|(child, (file, unshredded))| {
                    // Values beneath a null parent are undefined. Mask them before decoding a
                    // nested Variant, rather than decoding whatever bytes they hold.
                    let child = if file != unshredded && array.null_count() > 0 {
                        make_array(
                            child
                                .to_data()
                                .into_builder()
                                .nulls(NullBuffer::union(child.nulls(), array.nulls()))
                                .build()?,
                        )
                    } else {
                        Arc::clone(child)
                    };
                    unshred_array(&child, file, unshredded)
                })
                .collect::<Result<_>>()?;
            Arc::new(StructArray::try_new(
                unshredded_children.clone(),
                columns,
                array.nulls().cloned(),
            )?)
        }
        (DataType::List(file), DataType::List(unshredded)) => {
            let array = array.as_list::<i32>();
            Arc::new(ListArray::try_new(
                Arc::clone(unshredded),
                array.offsets().clone(),
                unshred_array(array.values(), file, unshredded)?,
                array.nulls().cloned(),
            )?)
        }
        (DataType::LargeList(file), DataType::LargeList(unshredded)) => {
            let array = array.as_list::<i64>();
            Arc::new(LargeListArray::try_new(
                Arc::clone(unshredded),
                array.offsets().clone(),
                unshred_array(array.values(), file, unshredded)?,
                array.nulls().cloned(),
            )?)
        }
        (DataType::FixedSizeList(file, size), DataType::FixedSizeList(unshredded, _)) => {
            let array = array.as_fixed_size_list();
            Arc::new(FixedSizeListArray::try_new(
                Arc::clone(unshredded),
                *size,
                unshred_array(array.values(), file, unshredded)?,
                array.nulls().cloned(),
            )?)
        }
        (DataType::Map(file, _), DataType::Map(unshredded, sorted)) => {
            let array = array.as_map();
            let entries: ArrayRef = Arc::new(array.entries().clone());
            let entries = unshred_array(&entries, file, unshredded)?;
            Arc::new(MapArray::try_new(
                Arc::clone(unshredded),
                array.offsets().clone(),
                entries.as_struct().clone(),
                array.nulls().cloned(),
                *sorted,
            )?)
        }
        (file, unshredded) => {
            return internal_err!("cannot unshred Variants in {file} as {unshredded}");
        }
    })
}

/// Unshreds the Variants in `input`, read from the file as `file`, into the type of `field`.
#[derive(Debug, Eq)]
struct UnshredVariant {
    input: Arc<dyn PhysicalExpr>,
    file: FieldRef,
    field: FieldRef,
}

impl UnshredVariant {
    fn new(input: Arc<dyn PhysicalExpr>, file: FieldRef, field: FieldRef) -> Self {
        Self { input, file, field }
    }
}

impl PartialEq for UnshredVariant {
    fn eq(&self, other: &Self) -> bool {
        self.input.eq(&other.input) && self.file.eq(&other.file) && self.field.eq(&other.field)
    }
}

impl Hash for UnshredVariant {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.input.hash(state);
        self.file.hash(state);
        self.field.hash(state);
    }
}

impl fmt::Display for UnshredVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UNSHRED_VARIANT({})", self.input)
    }
}

impl PhysicalExpr for UnshredVariant {
    fn return_field(&self, _input_schema: &Schema) -> Result<FieldRef> {
        Ok(Arc::clone(&self.field))
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let array = self.input.evaluate(batch)?.into_array(batch.num_rows())?;
        Ok(ColumnarValue::Array(unshred_array(
            &array,
            &self.file,
            &self.field,
        )?))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [input] = <[_; 1]>::try_from(children).map_err(|children| {
            internal_datafusion_err!("UnshredVariant expects one child, got {}", children.len())
        })?;
        Ok(Arc::new(Self::new(
            input,
            Arc::clone(&self.file),
            Arc::clone(&self.field),
        )))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.input.fmt_sql(f)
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
