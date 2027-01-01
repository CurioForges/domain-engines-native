use atelier_native_backends::assets::{Business, Catalog, Delivery, Route, SpecialCapability};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) fn route(name: &str) -> (Route, bool, &str) {
    let (name, delivery) = name.rsplit_once('-').expect("registered result mode");
    let (name, interaction) = name.rsplit_once('-').expect("registered interaction mode");
    let business = match name {
        "text" => Business::Text,
        "audio" => Business::Audio,
        "image" => Business::Image,
        "video" => Business::Video,
        "multimodal-vector" => Business::MultimodalVector,
        "multimodal-language" => Business::MultimodalLanguage,
        "inference" => Business::Inference,
        _ => unreachable!("unregistered business route"),
    };
    let delivery = match delivery {
        "single" => Delivery::Single,
        "stream" => Delivery::Stream,
        _ => unreachable!("unregistered result mode"),
    };
    (Route { business, delivery }, interaction == "session", name)
}

pub(crate) fn definitions(catalog: &Catalog) -> Vec<Value> {
    let mut review: Value =
        serde_json::from_str(include_str!("../../docs/issue-5-contract-review.json"))
            .expect("reviewed handler definitions");
    let Value::Array(mut handlers) = review["params"]["handlers"].take() else {
        unreachable!("reviewed handler array")
    };
    for handler in &mut handlers {
        let name = handler["name"]
            .as_str()
            .expect("registered name")
            .to_owned();
        if name == "cancel-queued" {
            handler["messages"][0]
                .as_object_mut()
                .unwrap()
                .remove("x-atelier-engines");
            continue;
        }
        let (route, session, business) = route(&name);
        let message = &mut handler["messages"][0];
        let mut models = Vec::new();
        let mut special: BTreeMap<&str, Vec<&SpecialCapability>> = BTreeMap::new();
        for asset in catalog.iter() {
            let capabilities: Vec<_> = asset
                .capabilities
                .iter()
                .filter(|entry| entry.route == route && (!session || entry.session))
                .map(|entry| {
                    if let Some(schema) = &entry.special {
                        special.entry(&schema.name).or_default().push(schema);
                        let mut description = json!({
                            "name":schema.name,"input_schema":schema.input_schema,
                            "result_schema":schema.result_schema
                        });
                        if let Some(chunk) = &schema.chunk_schema {
                            description["chunk_schema"] = chunk.clone();
                        }
                        description
                    } else {
                        let mut description = json!({"name":entry.intent.unwrap_or(business)});
                        if let Some(conditions) = &entry.conditions {
                            description["conditions"] = conditions.clone();
                        }
                        description
                    }
                })
                .collect();
            if !capabilities.is_empty() {
                models.push(json!({"model":asset.model,"capabilities":capabilities}));
            }
        }
        let extension = message["x-atelier-engines"].as_object_mut().unwrap();
        extension.remove("review_only");
        extension.insert("model_catalog".into(), json!(models));
        if !special.is_empty() {
            generate_branches(&mut message["data_schema"], "input", &special, |s| {
                Some(&s.input_schema)
            });
            generate_branches(&mut message["result_schema"], "result", &special, |s| {
                Some(&s.result_schema)
            });
            if route.delivery == Delivery::Stream {
                generate_branches(&mut message["chunk_schema"], "chunk", &special, |s| {
                    s.chunk_schema.as_ref()
                });
            }
        }
    }
    handlers
}

// Keep undeclared capabilities admissible so the asset selector can return its
// business error. A route can expose multiple asset schemas under one name.
fn generate_branches(
    schema: &mut Value,
    field: &str,
    capabilities: &BTreeMap<&str, Vec<&SpecialCapability>>,
    select: impl Fn(&SpecialCapability) -> Option<&Value>,
) {
    let mut branches = Vec::new();
    let mut definitions = serde_json::Map::new();
    schema["properties"][field] = json!({});
    for (capability, assets) in capabilities {
        let mut alternatives = Vec::new();
        for definition in assets.iter().filter_map(|asset| select(asset)) {
            let key = definitions.len().to_string();
            let pointer = format!("#/$defs/{key}");
            let mut definition = definition.clone();
            nest_references(&mut definition, &pointer);
            definitions.insert(key, definition);
            alternatives.push(json!({"$ref":pointer}));
        }
        branches.push(json!({
            "if":{"properties":{"capability":{"const":capability}}},
            "then":{"properties":{field:{"anyOf":alternatives}}}
        }));
    }
    schema["$defs"] = json!(definitions);
    schema["allOf"] = json!(branches);
}

fn nest_references(schema: &mut Value, pointer: &str) {
    if let Some(object) = schema.as_object_mut() {
        if let Some(reference) = object.get_mut("$ref")
            && let Some(path) = reference.as_str().and_then(|value| value.strip_prefix('#'))
        {
            *reference = json!(format!("{pointer}{path}"));
        }
        for keyword in [
            "$defs",
            "properties",
            "patternProperties",
            "dependentSchemas",
        ] {
            if let Some(children) = object.get_mut(keyword).and_then(Value::as_object_mut) {
                for child in children.values_mut() {
                    nest_references(child, pointer);
                }
            }
        }
        for keyword in ["allOf", "anyOf", "oneOf", "prefixItems"] {
            if let Some(children) = object.get_mut(keyword).and_then(Value::as_array_mut) {
                for child in children {
                    nest_references(child, pointer);
                }
            }
        }
        for keyword in [
            "if",
            "then",
            "else",
            "not",
            "items",
            "contains",
            "propertyNames",
            "additionalProperties",
            "unevaluatedProperties",
            "unevaluatedItems",
            "contentSchema",
        ] {
            if let Some(child) = object.get_mut(keyword) {
                nest_references(child, pointer);
            }
        }
    }
}
