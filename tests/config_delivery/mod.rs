//! Shared fixture: strata config builder used by all `config_delivery` tests.

mod strata;
mod poly;
mod cleanup;

use strata_localai_backend::server_manager::ServerConfig;
use strata_localai_backend::server_manager::builders::server_config_defaults;

/// Build a default strata `ServerConfig` with typical paths set.
#[must_use]
pub fn make_strata_config() -> ServerConfig {
    let mut config = server_config_defaults();
    config.model_name = "qwen3.8".to_string();
    config.model_file = "/models/qwen3.8-flash-next-Q2_0-00001-of-00004.gguf".to_string();
    config.engine = "/home/user/Progs/PolyStrata/engine/strata".to_string();
    config.expert_profile = Some("/models/expert-profile.bin".to_string());
    config.tokenizer = Some("/home/user/Progs/PolyStrata/pack/full/tokenizer".to_string());
    config.lib_dirs = vec!["/usr/lib".to_string(), "/opt/lib".to_string()];
    config.log_path = Some("/var/log/strata.log".to_string());
    config.cuda_version = Some(12);
    config.vision = true;
    config
}
