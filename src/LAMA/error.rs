use thiserror::Error;

#[derive(Error, Debug)]
pub enum LAMAError {
    #[error("Failed to write to file: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serde Json Error: {0}")]
    SerdeJson(#[from] serde_json::Error),
}
