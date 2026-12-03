//! Reading a network from the JSON of `chess_lab.models.export_uci`: its `schema`, its `features`
//! and its `layers`, with the weights rounded to `f32` as they are read. The `name` and the
//! `source_sha256` of the file say where it comes from and are not read.

use super::{Layer, Net};

/// The inputs the networks read: the only `features` a file may name.
const FEATURES: &str = "pst_threats";

/// Version of the file format that this reader knows. A file without `schema`, or with a greater
/// one, is rejected: the same shapes could mean something else (another bucket rule, another
/// activation) and would load and play badly. Raise it with every change of meaning, and
/// `export_uci` writes this number.
pub const SCHEMA: u64 = 1;

impl Net {
    /// A network from the JSON of `chess_lab.models.export_uci`: its `schema` and `features` and its
    /// `layers`, each with `fan_in`, `fan_out`, row-major `weights` and `bias`. The `"perspective"`
    /// field may be absent or `"both"`: the networks of the side to move alone are no longer read.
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
        if !matches!(
            value.get("perspective").map(|p| p.as_str()),
            None | Some(Some("both"))
        ) {
            return Err("model: the perspective must be both".into());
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
        let Ok([accumulator, output]) = <[Layer; 2]>::try_from(layers) else {
            return Err("model: a network has an accumulator and an output layer".into());
        };
        Net::new(accumulator, output)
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
    fn the_provenance_fields_are_ignored() {
        let extra = r#""name":"some_net","source_sha256":"abc","#;
        assert!(loads(&net_json(extra, INPUTS, 16, 1)));
    }

    #[test]
    fn the_perspective_field_is_absent_or_both() {
        let with = |value: &str| {
            let extra = format!(r#""perspective":"{value}","#);
            loads(&net_json(&extra, INPUTS, 16, 1))
        };
        assert!(with("both"));
        assert!(!with("side_to_move"));
        assert!(!with("white"));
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
    fn there_is_no_third_layer() {
        let file = net_json("", INPUTS, 16, 1);
        let head = r#"},{"fan_in":1,"fan_out":1,"weights":[1.0],"bias":[0.0]}]}"#;
        assert!(!loads(&file.replacen("}]}", head, 1)));
    }
}
