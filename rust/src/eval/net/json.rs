//! Reading a network from the JSON file that the laboratory saves (`chess_lab.models.store`): its
//! `schema`, its `features` and its two or three `layers` (the third, a head per bucket), with the weights rounded to `f32` as they are read.
//! Other fields, such as the `rep` the laboratory trained it with, are not read here.

use super::{Layer, Net};
use crate::eval::FEATURES;

/// Version of the file format that this reader knows. A file without `schema`, or with a greater
/// one, is rejected: the same shapes could mean something else (another bucket rule, another
/// activation) and would load and play badly. Raise it with every change of meaning; the
/// laboratory writes this number. Version 2 adds the `rep` of the laboratory and keeps the
/// meaning of the layers of version 1, which still loads.
pub const SCHEMA: u64 = 2;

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
        if value["features"].as_str() != Some(FEATURES) {
            return Err(format!("model: the features must be {FEATURES}"));
        }
        let numbers = |value: &serde_json::Value| -> Result<Vec<f32>, String> {
            value
                .as_array()
                .ok_or("model: no weights")?
                .iter()
                .map(|w| {
                    w.as_f64()
                        .map(|w| w as f32)
                        .ok_or("model: weight is not a number".to_string())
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
        let mut layers = layers.into_iter();
        let (Some(accumulator), Some(output), head, None) =
            (layers.next(), layers.next(), layers.next(), layers.next())
        else {
            return Err(
                "model: a network has an accumulator, an output layer and at most a head".into(),
            );
        };
        Net::new(accumulator, output, head)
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
    }

    #[test]
    fn the_shapes_of_the_layers_are_checked() {
        assert!(loads(&net_json("", INPUTS, 16, 8)));
        assert!(!loads(&net_json("", 768, 16, 8)));
        assert!(!loads(&net_json("", INPUTS, 8, 8)));
        assert!(!loads(&net_json("", INPUTS, 16, 33)));
    }

    #[test]
    fn a_third_layer_is_a_head_per_bucket_and_a_fourth_is_rejected() {
        let file = net_json("", INPUTS, 16, 16);
        let head = r#"},{"fan_in":2,"fan_out":8,"weights":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"bias":[0,0,0,0,0,0,0,0]}]}"#;
        let with_head = file.replacen("}]}", head, 1);
        assert!(loads(&with_head));
        assert!(!loads(
            &net_json("", INPUTS, 16, 15).replacen("}]}", head, 1)
        ));
        let fourth = r#"},{"fan_in":8,"fan_out":1,"weights":[1,1,1,1,1,1,1,1],"bias":[0]}]}"#;
        assert!(!loads(&with_head.replacen("}]}", fourth, 1)));
    }
}
