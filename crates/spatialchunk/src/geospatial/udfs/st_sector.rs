// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::sync::Arc;

use arrow::compute::cast;
use arrow_array::Array;
use arrow_schema::{DataType, FieldRef};
use datafusion::common::cast::as_float64_array;
use datafusion::common::{exec_err, plan_err, Result, ScalarValue};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};

use crate::geospatial::geos::raw_geo::{GeoType, RawGeo};

const DEFAULT_POINTS_PER_DEGREE: usize = 10;

//******************************************************************************
// `st_sector(point, radius, start, width [, points_per_degree])` returns the
// circular sector around each point, from `start` to `start + width` degrees,
// counter clockwise from the +x axis.
//******************************************************************************
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct StSectorUdf {
    signature: Signature,
}

impl Default for StSectorUdf {
    fn default() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for StSectorUdf {
    fn name(&self) -> &str {
        "st_sector"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if !(4..=5).contains(&arg_types.len()) {
            return plan_err!(
                "st_sector expects 4 or 5 arguments, got {}",
                arg_types.len()
            );
        }
        let mut coerced = vec![arg_types[0].clone()];
        for (name, t) in ["radius", "start", "width"].iter().zip(&arg_types[1..4]) {
            if !t.is_numeric() && !t.is_null() {
                return plan_err!("st_sector: {name} must be numeric, got {t}");
            }
            coerced.push(DataType::Float64);
        }
        if let Some(t) = arg_types.get(4) {
            if !t.is_integer() {
                return plan_err!("st_sector: points_per_degree must be an integer, got {t}");
            }
            coerced.push(DataType::Int64);
        }
        Ok(coerced)
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Binary)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let geo_type = GeoType::from_field(self.name(), args.arg_fields[0].as_ref())?;
        Ok(geo_type.to_field(self.name(), DataType::Binary, true))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let points_per_degree = match args.args.get(4) {
            None => DEFAULT_POINTS_PER_DEGREE,
            Some(ColumnarValue::Scalar(ScalarValue::Int64(Some(n)))) if *n > 0 => *n as usize,
            Some(ColumnarValue::Scalar(ScalarValue::Int64(Some(n)))) => {
                return exec_err!("st_sector: points_per_degree must be positive, got {n}")
            }
            Some(_) => return exec_err!("st_sector: points_per_degree must be a literal"),
        };

        let arrays = ColumnarValue::values_to_arrays(&args.args[..4])?;
        let geoms = RawGeo::try_new(args.arg_fields[0].as_ref(), Arc::clone(&arrays[0]))?;
        let floats = arrays[1..4]
            .iter()
            .map(|a| cast(a, &DataType::Float64))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let radii = as_float64_array(&floats[0])?;
        let starts = as_float64_array(&floats[1])?;
        let widths = as_float64_array(&floats[2])?;

        let radius_at = |i| (!radii.is_null(i)).then(|| radii.value(i));
        let start_at = |i| (!starts.is_null(i)).then(|| starts.value(i));
        let width_at = |i| (!widths.is_null(i)).then(|| widths.value(i));
        Ok(geoms
            .sector(radius_at, start_at, width_at, points_per_degree)?
            .into_columnar_value())
    }
}

#[cfg(test)]
mod udf_tests {
    use std::f64::consts::PI;
    use std::sync::Arc;

    use arrow_array::{Array, BinaryArray};
    use arrow_schema::Field;
    use geos::Geom;
    use serde_json::Value;

    use super::*;
    use crate::geospatial::common::wkb::GeoMetadata;

    fn crs() -> Option<Value> {
        Some(Value::String("EPSG:4326".into()))
    }

    fn point_field() -> FieldRef {
        GeoType::geometry(crs()).to_field("point", DataType::Binary, true)
    }

    fn float_field(name: &str) -> FieldRef {
        Arc::new(Field::new(name, DataType::Float64, true))
    }

    #[test]
    fn test_udf_names() {
        assert_eq!(StSectorUdf::default().name(), "st_sector");
    }

    #[test]
    fn test_st_sector_return_field() {
        let fields = [
            point_field(),
            float_field("radius"),
            float_field("start"),
            float_field("width"),
        ];
        let args = ReturnFieldArgs {
            arg_fields: &fields,
            scalar_arguments: &[None, None, None, None],
        };
        let field = StSectorUdf::default().return_field_from_args(args).unwrap();

        assert_eq!(field.data_type(), &DataType::Binary);
        let geo_type = GeoType::from_field(field.name(), field.as_ref()).unwrap();
        assert!(!geo_type.is_geography());
        assert_eq!(GeoMetadata::from_field(&field).unwrap().crs, crs());
    }

    #[test]
    fn test_st_sector_area() {
        let (radius, width) = (10.0, 60.0);
        let points = RawGeo::from_points([Some((1.0, 2.0)), None], crs())
            .unwrap()
            .into_array();
        let scalar = |v: f64| ColumnarValue::Scalar(ScalarValue::Float64(Some(v)));

        let args = ScalarFunctionArgs {
            args: vec![
                ColumnarValue::Array(points),
                scalar(radius),
                scalar(15.0),
                scalar(width),
            ],
            arg_fields: vec![
                point_field(),
                float_field("radius"),
                float_field("start"),
                float_field("width"),
            ],
            number_rows: 2,
            return_field: Arc::new(Field::new("out", DataType::Binary, true)),
            config_options: Arc::new(datafusion::config::ConfigOptions::default()),
        };

        let out = match StSectorUdf::default().invoke_with_args(args).unwrap() {
            ColumnarValue::Array(a) => a,
            _ => panic!("expected array"),
        };
        let out = out.as_any().downcast_ref::<BinaryArray>().unwrap();

        let sector = geos::Geometry::new_from_wkb(out.value(0)).unwrap();
        assert!(sector.is_valid());
        let expected = width / 360.0 * PI * radius * radius;
        let area = sector.area().unwrap();
        assert!(
            (area - expected).abs() / expected < 1e-6,
            "area {area}, expected {expected}"
        );
        assert!(out.is_null(1));
    }
}
