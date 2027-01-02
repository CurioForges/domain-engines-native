use super::{abi, accepted};
use atelier_native_backends::assets::GpuLoadKey;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

const CATEGORY: &str = "gpu-initial-load-v1";

pub struct Storage(pub std::collections::BTreeMap<String, String>);

#[derive(Deserialize)]
struct Page {
    items: Vec<Row>,
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
struct Row {
    data: Prediction,
}

#[derive(Deserialize)]
struct Prediction {
    key: GpuLoadKey,
    bytes: u64,
}

impl Storage {
    pub fn read(&self, scope: u64) -> Result<Vec<(GpuLoadKey, u64)>, abi::Error> {
        let mut predictions = Vec::new();
        for profile in self.0.values() {
            let mut params = json!({"category":CATEGORY,"filter":{"profile":profile},"page":true});
            loop {
                let reply = accepted(abi::storage(
                    scope,
                    "StorageQuery",
                    Some(&json!({"params":params})),
                )?)?;
                let page: Page = serde_json::from_value(reply)?;
                predictions.extend(
                    page.items
                        .into_iter()
                        .map(|row| (row.data.key, row.data.bytes)),
                );
                match page.next_cursor {
                    Some(cursor) => params["cursor"] = json!(cursor),
                    None => break,
                }
            }
        }
        Ok(predictions)
    }

    pub fn write(&self, scope: u64, key: &GpuLoadKey, bytes: u64) -> Result<(), abi::Error> {
        let profile = self
            .0
            .get(key.model())
            .ok_or("no matching model GPU-load profile")?;
        let id = format!(
            "{CATEGORY}-{:x}",
            Sha256::digest(serde_json::to_vec(&(profile, key))?)
        );
        accepted(abi::storage(
            scope,
            "StorageInsert",
            Some(&json!({
                "params":{"category":CATEGORY,"record_id":id,"permanent":true,"upsert":true},
                "data":{"profile":profile,"key":key,"bytes":bytes}
            })),
        )?)?;
        Ok(())
    }
}
