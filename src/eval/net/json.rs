//! Reading a network from the JSON file that the laboratory saves (`chess_lab.models.store`): its
//! `schema`, its `features` and its `layers`, with the weights rounded to `f32` as they are read.
//! Other fields, such as the `rep` the laboratory trained it with, are not read here.

use super::{Layer, Net};
use crate::eval::{Family, FEATURES, KPZ_FEATURES};

/// Version of the file format that this reader knows. A file without `schema`, or with a greater
/// one, is rejected: the same shapes could mean something else (another bucket rule, another
/// activation) and would load and play badly. Raise it with every change of meaning; the
/// laboratory writes this number. Version 2 adds the `rep` of the laboratory and keeps the
/// meaning of the layers of version 1, which still loads.
pub(crate) const SCHEMA: u64 = 2;

impl Net {
    /// A network from its JSON file: its `schema` and `features` and its `layers`, each with
    /// `fan_in`, `fan_out`, row-major `weights` and `bias`.
    pub fn from_json(text: &str) -> Result<Net, String> {
        let value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        match value["schema"].as_u64() {
            None => return Err("model: the file has no schema".into()),
            Some(schema) if schema > SCHEMA => {
                return Err(format!(
                    "model: schema {schema} is newer than the {SCHEMA} this engine reads"
                ))
            }
            Some(_) => {}
        }
        let Some(family) = value["features"].as_str().and_then(Family::from_name) else {
            return Err(format!(
                "model: the features must be {FEATURES} or {KPZ_FEATURES}"
            ));
        };
        let numbers = |value: &serde_json::Value| -> Result<Vec<f32>, String> {
            value
                .as_array()
                .ok_or("model: no weights")?
                .iter()
                .map(|w| {
                    let w = w
                        .as_f64()
                        .ok_or("model: weight is not a number".to_string())?
                        as f32;
                    if w.is_finite() {
                        Ok(w)
                    } else {
                        Err("model: weight is not finite".to_string())
                    }
                })
                .collect()
        };
        let layers = value["layers"]
            .as_array()
            .ok_or("model: layers is not a list")?
            .iter()
            .map(|layer| {
                let size = |key: &str| {
                    layer[key]
                        .as_u64()
                        .map(|n| n as usize)
                        .ok_or(format!("model: layer has no {key}"))
                };
                Ok(Layer {
                    fan_in: size("fan_in")?,
                    fan_out: size("fan_out")?,
                    weights: numbers(&layer["weights"])?,
                    bias: numbers(&layer["bias"])?,
                })
            })
            .collect::<Result<Vec<Layer>, String>>()?;
        let Ok([accumulator, output]) = <[Layer; 2]>::try_from(layers) else {
            return Err("model: a network has an accumulator and an output layer".into());
        };
        Net::with_family(family, accumulator, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::INPUTS;

    /// The file of a network of eight units in the accumulator, with `rows` inputs and an output
    /// layer of `last_in` inputs and `units` units, the `extra` fields before the layers.
    fn net_json(extra: &str, rows: usize, last_in: usize, units: usize) -> String {
        let first = format!(
            r#"{{"fan_in":{rows},"fan_out":8,"weights":{:?},"bias":{:?}}}"#,
            vec![0.0; rows * 8],
            [0.5; 8]
        );
        let last = format!(
            r#"{{"fan_in":{last_in},"fan_out":{units},"weights":{:?},"bias":{:?}}}"#,
            vec![1.0; last_in * units],
            vec![0.0; units]
        );
        format!(r#"{{"schema":{SCHEMA},"features":"{FEATURES}",{extra}"layers":[{first},{last}]}}"#)
    }

    fn loads(text: &str) -> bool {
        Net::from_json(text).is_ok()
    }

    #[test]
    fn the_schema_is_required_and_not_newer_than_the_reader() {
        let file = net_json("", INPUTS, 16, 1);
        assert!(loads(&file));
        let field = format!(r#""schema":{SCHEMA},"#);
        let without = file.replace(&field, "");
        assert!(Net::from_json(&without)
            .err()
            .unwrap()
            .contains("no schema"));
        let newer = file.replace(&field, &format!(r#""schema":{},"#, SCHEMA + 1));
        assert!(Net::from_json(&newer).err().unwrap().contains("newer"));
        assert!(!loads(&file.replace(&field, r#""schema":"1","#)));
    }

    #[test]
    fn the_fields_of_the_laboratory_are_ignored() {
        let extra = r#""rep":{"k":0.00368208,"mate_keep":0.1},"#;
        assert!(loads(&net_json(extra, INPUTS, 16, 1)));
    }

    #[test]
    fn only_the_features_of_the_engine_load() {
        let file = net_json("", INPUTS, 16, 1);
        assert!(!loads(&file.replace(FEATURES, "pst_slotted")));
        let error = Net::from_json(&file.replace(FEATURES, "pst_slotted"));
        assert!(error.err().unwrap().contains("pst_threats_kpz"));
    }

    #[test]
    fn the_rows_of_the_first_layer_are_those_of_the_family_it_names() {
        let kpz_inputs = Family::PstThreatsKpz.set().inputs;
        let kpz = |rows| net_json("", rows, 16, 1).replace(FEATURES, KPZ_FEATURES);
        assert!(loads(&kpz(kpz_inputs)));
        assert!(!loads(&kpz(INPUTS)));
        assert!(!loads(&net_json("", kpz_inputs, 16, 1)));
    }

    #[test]
    fn the_shapes_of_the_layers_are_checked() {
        assert!(loads(&net_json("", INPUTS, 16, 8)));
        assert!(!loads(&net_json("", 768, 16, 8)));
        assert!(!loads(&net_json("", INPUTS, 8, 8)));
        assert!(!loads(&net_json("", INPUTS, 16, 33)));
    }

    #[test]
    fn a_weight_that_is_not_finite_as_f32_is_rejected() {
        let file = net_json("", INPUTS, 16, 1);
        // 1e40 fits an f64 but rounds to infinity as f32
        let big = file.replacen("0.0", "1e40", 1);
        assert!(Net::from_json(&big).err().unwrap().contains("not finite"));
        let nan = file.replacen("0.0", "NaN", 1);
        assert!(!loads(&nan));
    }

    #[test]
    fn a_width_of_0_and_a_layer_that_overflows_are_errors() {
        let empty = r#"{"fan_in":3463,"fan_out":0,"weights":[],"bias":[]}"#;
        let last = r#"{"fan_in":0,"fan_out":1,"weights":[],"bias":[0.0]}"#;
        let file =
            format!(r#"{{"schema":{SCHEMA},"features":"{FEATURES}","layers":[{empty},{last}]}}"#);
        assert!(!loads(&file));
        let huge = r#"{"fan_in":773,"fan_out":4611686018427387904,"weights":[],"bias":[]}"#;
        let file =
            format!(r#"{{"schema":{SCHEMA},"features":"{FEATURES}","layers":[{huge},{last}]}}"#);
        assert!(Net::from_json(&file).is_err());
    }

    #[test]
    fn there_is_no_third_layer() {
        let file = net_json("", INPUTS, 16, 1);
        let head = r#"},{"fan_in":1,"fan_out":1,"weights":[1.0],"bias":[0.0]}]}"#;
        assert!(!loads(&file.replacen("}]}", head, 1)));
    }
}
