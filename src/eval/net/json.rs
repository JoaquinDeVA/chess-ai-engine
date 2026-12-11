//! Reading a network from the JSON file that the laboratory saves (`chess_lab.models.store`): its
//! `schema`, its `features` and its `layers`, with the weights rounded to `f32` as they are read.
//! A file of schema 3 also names the `activation`, the `perspective`, the `width` and the
//! `output_buckets`, which must agree with what this engine does and with the layers; the `name`
//! and the `rep` the laboratory trained it with are accepted and not used.

use std::path::{Component, Path, PathBuf};

use super::{Layer, Net, ACTIVATION, PERSPECTIVE};
use crate::eval::FEATURES;

/// Version of the file format that this reader knows. A file without `schema`, with 0 or with a
/// greater one is rejected: the same shapes could mean something else (another bucket rule,
/// another activation) and would load and play badly. Raise it with every change of meaning; the
/// laboratory writes this number. Version 2 adds the `rep` of the laboratory and version 3 the
/// `name`, `activation`, `perspective`, `width` and `output_buckets`; both keep the meaning of the
/// layers of version 1, which still loads.
pub const SCHEMA: u64 = 3;

/// The file name of a model inside its directory.
const MODEL_FILE: &str = "model.json";

impl Net {
    /// A network from its JSON file: its `schema` and `features` and its `layers`, each with
    /// `fan_in`, `fan_out`, row-major `weights` and `bias`.
    pub fn from_json(text: &str) -> Result<Net, String> {
        let value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let schema = match value["schema"].as_u64() {
            None => return Err("model: the file has no schema".into()),
            Some(0) => return Err("model: schema 0 does not exist".into()),
            Some(schema) if schema > SCHEMA => {
                return Err(format!(
                    "model: schema {schema} is newer than the {SCHEMA} this engine reads"
                ))
            }
            Some(schema) => schema,
        };
        if value["features"].as_str() != Some(FEATURES) {
            return Err(format!("model: the features must be {FEATURES}"));
        }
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
        if schema >= 3 {
            check_declared(&value, accumulator.fan_out, output.fan_out)?;
        }
        Net::new(accumulator, output)
    }

    /// A network from `path`: a model file, or a directory with a `model.json` in it.
    pub fn from_path(path: &Path) -> Result<Net, String> {
        let file = if path.is_dir() {
            path.join(MODEL_FILE)
        } else {
            path.to_path_buf()
        };
        let text = std::fs::read_to_string(&file)
            .map_err(|e| format!("model: cannot read {}: {e}", file.display()))?;
        Net::from_json(&text).map_err(|e| format!("{e} ({})", file.display()))
    }
}

/// What a file of schema 3 says about itself must be what this engine does and what its layers
/// are.
fn check_declared(value: &serde_json::Value, width: usize, buckets: usize) -> Result<(), String> {
    let text = |key: &str, expected: &str| match value[key].as_str() {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(format!(
            "model: the {key} is {found}, this engine reads {expected}"
        )),
        None => Err(format!(
            "model: the {key} is missing, this engine reads {expected}"
        )),
    };
    text("activation", ACTIVATION)?;
    text("perspective", PERSPECTIVE)?;
    let number = |key: &str, layer: usize| match value[key].as_u64() {
        Some(found) if found == layer as u64 => Ok(()),
        Some(found) => Err(format!(
            "model: the {key} is {found}, the layers have {layer}"
        )),
        None => Err(format!("model: the {key} is missing")),
    };
    number("width", width)?;
    number("output_buckets", buckets)?;
    if !value["name"].is_null() && !value["name"].is_string() {
        return Err("model: the name is not a string".into());
    }
    if !value["rep"].is_null() && !value["rep"].is_object() {
        return Err("model: the rep is not an object".into());
    }
    Ok(())
}

/// The file of the model `spec`: a directory with a `model.json`, a file, or (with `models_dir`)
/// the name of a model in it, as a directory `<name>/model.json` or a file `<name>.json`.
pub fn resolve_model_path(spec: &str, models_dir: Option<&Path>) -> Result<PathBuf, String> {
    let path = Path::new(spec);
    if path.is_dir() {
        let file = path.join(MODEL_FILE);
        return if file.is_file() {
            Ok(file)
        } else {
            Err(format!("model: {spec} has no {MODEL_FILE}"))
        };
    }
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if let Some(dir) = models_dir {
        let is_a_name =
            !spec.is_empty() && path.components().all(|c| matches!(c, Component::Normal(_)));
        if is_a_name {
            let folder = dir.join(spec).join(MODEL_FILE);
            if folder.is_file() {
                return Ok(folder);
            }
            let file = dir.join(format!("{spec}.json"));
            if file.is_file() {
                return Ok(file);
            }
        }
    }
    Err(format!(
        "model: {spec} is not a model file, a model directory or a model name"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::INPUTS;

    /// The file of a network of eight units in the accumulator, with `rows` inputs and an output
    /// layer of `last_in` inputs and `units` units, with the given `schema` and the `extra` fields
    /// before the layers.
    fn net_json_of(schema: u64, extra: &str, rows: usize, last_in: usize, units: usize) -> String {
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
        format!(r#"{{"schema":{schema},"features":"{FEATURES}",{extra}"layers":[{first},{last}]}}"#)
    }

    /// The fields that schema 3 declares, consistent with a network of width 8 and one bucket.
    const DECLARED: &str = r#""name":"m","activation":"crelu","perspective":"both","width":8,"output_buckets":1,"rep":{"k":0.5},"#;

    fn net_json(extra: &str, rows: usize, last_in: usize, units: usize) -> String {
        net_json_of(SCHEMA, &format!("{DECLARED}{extra}"), rows, last_in, units)
    }

    fn loads(text: &str) -> bool {
        Net::from_json(text).is_ok()
    }

    fn error(text: &str) -> String {
        Net::from_json(text).err().expect("it must not load")
    }

    #[test]
    fn the_schema_is_required_and_not_newer_than_the_reader() {
        let file = net_json("", INPUTS, 16, 1);
        assert!(loads(&file));
        let field = format!(r#""schema":{SCHEMA},"#);
        assert!(error(&file.replace(&field, "")).contains("no schema"));
        let newer = file.replace(&field, &format!(r#""schema":{},"#, SCHEMA + 1));
        assert!(error(&newer).contains("newer"));
        assert!(!loads(&file.replace(&field, r#""schema":"1","#)));
    }

    #[test]
    fn schema_0_is_rejected() {
        assert!(error(&net_json_of(0, "", INPUTS, 16, 1)).contains("schema 0"));
        assert!(error(&net_json_of(0, DECLARED, INPUTS, 16, 1)).contains("schema 0"));
    }

    #[test]
    fn schemas_1_2_and_3_load() {
        assert!(loads(&net_json_of(1, "", INPUTS, 16, 1)));
        assert!(loads(&net_json_of(2, r#""rep":{"k":0.5},"#, INPUTS, 16, 1)));
        assert!(loads(&net_json_of(3, DECLARED, INPUTS, 16, 1)));
        // an older schema does not need the fields of the newer one
        assert!(loads(&net_json_of(2, "", INPUTS, 16, 1)));
    }

    #[test]
    fn schema_3_declares_what_the_engine_reads() {
        let file = net_json("", INPUTS, 16, 1);
        for (from, to, word) in [
            (r#""activation":"crelu","#, "", "activation"),
            (
                r#""activation":"crelu""#,
                r#""activation":"relu""#,
                "activation",
            ),
            (r#""perspective":"both","#, "", "perspective"),
            (
                r#""perspective":"both""#,
                r#""perspective":"mover""#,
                "perspective",
            ),
            (r#""width":8"#, r#""width":16"#, "width"),
            (r#""width":8,"#, "", "width"),
            (
                r#""output_buckets":1"#,
                r#""output_buckets":8"#,
                "output_buckets",
            ),
            (r#""output_buckets":1,"#, "", "output_buckets"),
            (r#""name":"m""#, r#""name":3"#, "name"),
            (r#""rep":{"k":0.5}"#, r#""rep":[]"#, "rep"),
        ] {
            let broken = file.replace(from, to);
            assert_ne!(broken, file, "{from}");
            let message = error(&broken);
            assert!(message.contains(word), "{from}: {message}");
        }
        // the name and the rep are optional
        let bare = file
            .replace(r#""name":"m","#, "")
            .replace(r#""rep":{"k":0.5},"#, "");
        assert!(loads(&bare));
    }

    #[test]
    fn only_the_features_of_the_engine_load() {
        let file = net_json("", INPUTS, 16, 1);
        assert!(!loads(&file.replace(FEATURES, "pst_slotted")));
        assert!(!loads(&file.replace(FEATURES, "pst_threats_kpz")));
        assert!(!loads(
            &net_json_of(1, "", INPUTS, 16, 1).replace(FEATURES, "pst_threats_kpz")
        ));
    }

    #[test]
    fn the_shapes_of_the_layers_are_checked() {
        assert!(loads(&net_json_of(2, "", INPUTS, 16, 8)));
        assert!(!loads(&net_json_of(2, "", 768, 16, 8)));
        assert!(!loads(&net_json_of(2, "", INPUTS, 8, 8)));
        assert!(!loads(&net_json_of(2, "", INPUTS, 16, 33)));
    }

    #[test]
    fn a_weight_that_is_not_finite_as_f32_is_rejected() {
        let file = net_json("", INPUTS, 16, 1);
        // 1e40 fits an f64 but rounds to infinity as f32
        let big = file.replacen("0.0", "1e40", 1);
        assert!(error(&big).contains("not finite"));
        let nan = file.replacen("0.0", "NaN", 1);
        assert!(!loads(&nan));
    }

    #[test]
    fn a_width_of_0_and_a_layer_that_overflows_are_errors() {
        let empty = r#"{"fan_in":3463,"fan_out":0,"weights":[],"bias":[]}"#;
        let last = r#"{"fan_in":0,"fan_out":1,"weights":[],"bias":[0.0]}"#;
        let file = format!(r#"{{"schema":2,"features":"{FEATURES}","layers":[{empty},{last}]}}"#);
        assert!(!loads(&file));
        let huge = r#"{"fan_in":773,"fan_out":4611686018427387904,"weights":[],"bias":[]}"#;
        let file = format!(r#"{{"schema":2,"features":"{FEATURES}","layers":[{huge},{last}]}}"#);
        assert!(Net::from_json(&file).is_err());
    }

    #[test]
    fn there_is_no_third_layer() {
        let file = net_json("", INPUTS, 16, 1);
        let head = r#"},{"fan_in":1,"fan_out":1,"weights":[1.0],"bias":[0.0]}]}"#;
        assert!(!loads(&file.replacen("}]}", head, 1)));
    }

    #[test]
    fn the_net_reports_its_width_and_buckets() {
        let net = Net::from_json(&net_json("", INPUTS, 16, 1)).unwrap();
        assert_eq!((net.width(), net.buckets()), (8, 1));
    }

    /// A directory of the tests, empty and new, removed at the end of the test.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Scratch {
            let dir =
                std::env::temp_dir().join(format!("chess_core_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_model_is_found_by_file_directory_or_name() {
        let scratch = Scratch::new("resolve");
        let root = &scratch.0;
        let json = net_json("", INPUTS, 16, 1);
        let file = root.join("alone.json");
        std::fs::write(&file, &json).unwrap();
        let folder = root.join("folder");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("model.json"), &json).unwrap();
        let empty = root.join("empty");
        std::fs::create_dir(&empty).unwrap();
        let models = root.join("models");
        std::fs::create_dir_all(models.join("named")).unwrap();
        std::fs::write(models.join("named").join("model.json"), &json).unwrap();
        std::fs::write(models.join("flat.json"), &json).unwrap();

        let by = |spec: &str, dir: Option<&Path>| resolve_model_path(spec, dir);
        let file_spec = file.to_str().unwrap();
        let folder_spec = folder.to_str().unwrap();
        assert_eq!(by(file_spec, None).unwrap(), file);
        assert_eq!(by(folder_spec, None).unwrap(), folder.join("model.json"));
        assert!(by(empty.to_str().unwrap(), None)
            .unwrap_err()
            .contains("no model.json"));
        assert_eq!(
            by("named", Some(&models)).unwrap(),
            models.join("named").join("model.json")
        );
        assert_eq!(by("flat", Some(&models)).unwrap(), models.join("flat.json"));
        assert!(by("missing", Some(&models)).is_err());
        assert!(by("named", None).is_err());
        // a name cannot climb out of the models directory
        assert!(by("../alone", Some(&models)).is_err());
        assert!(by("../folder", Some(&models)).is_err());

        // and the network loads from a file or a directory
        assert!(Net::from_path(&file).is_ok());
        assert!(Net::from_path(&folder).is_ok());
        assert!(Net::from_path(&empty).is_err());
    }
}
