//! Serde deserialization helpers for parsing string-based config values.
//!
//! Contains `StrAs<T>` (generic string-to-type wrapper), `StrAsBool`
//! (boolean string parser), and `deserialize_lib_dirs` (colon-separated path list).

use std::str::FromStr;

use serde::Deserialize;

/// Serde wrapper that deserializes a String from a `HashMap` into type T.
/// On parse failure, returns the default value of T.
///
/// This enables serde to deserialize from `HashMap`<String, String> where
/// values are always strings but struct fields may be bool, u16, f64, etc.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrAs<T>(pub T);

// Generic Deserialize impl (below) handles all StrAs<T> types.

/// Generic `Deserialize` for `StrAs<T>`: deserialize the string value, then
/// parse it into `T` using `FromStr`. On parse failure, returns `T::default()`.
///
/// This enables `ParsedOptions` to derive `Deserialize` while using `StrAs<T>`
/// fields. The `#[serde(flatten)]` on `raw_args` collects unknown keys into the
/// `HashMap<String, String>` catch-all.
impl<'de, T: FromStr + Default> serde::Deserialize<'de> for StrAs<T>
where
    T::Err: std::fmt::Display,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ContentVisitor<T>(std::marker::PhantomData<T>);

        impl<T: FromStr + Default> serde::de::Visitor<'_> for ContentVisitor<T>
        where
            T::Err: std::fmt::Display,
        {
            type Value = StrAs<T>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(
                    formatter,
                    "a string parseable as {}",
                    std::any::type_name::<T>()
                )
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match v.parse::<T>() {
                    Ok(val) => Ok(StrAs(val)),
                    Err(_) => Ok(StrAs(T::default())),
                }
            }
        }

        deserializer.deserialize_str(ContentVisitor(std::marker::PhantomData))
    }
}

/// Serde wrapper for boolean fields that accepts `"true"`, `"false"`, `"1"`, `"0"`
/// (case-insensitive). On parse failure, returns `false`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrAsBool(pub bool);

/// Custom deserializer for `lib_dirs`: splits a colon-separated string into
/// a `Vec<String>`.  If the value is empty, returns an empty vec.
///
/// # Errors
///
/// Propagates deserialization errors from the serde backend.
pub(super) fn deserialize_lib_dirs<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    if s.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(s.split(':').map(std::string::ToString::to_string).collect())
    }
}

/// `Deserialize` for `StrAsBool`: accepts `"true"`, `"false"`, `"1"`, `"0"`
/// (case-insensitive). On parse failure, returns `false`.
impl<'de> serde::Deserialize<'de> for StrAsBool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BoolVisitor;

        impl serde::de::Visitor<'_> for BoolVisitor {
            type Value = StrAsBool;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(formatter, "a boolean string (true/false/1/0)")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match v.to_lowercase().as_str() {
                    "true" | "1" => Ok(StrAsBool(true)),
                    "false" | "0" => Ok(StrAsBool(false)),
                    _ => Err(serde::de::Error::custom(format!(
                        "provided string was not `true` or `false` (got: {v})"
                    ))),
                }
            }
        }

        deserializer.deserialize_str(BoolVisitor)
    }
}

/// Optional boolean deserializer: parses `"true"`/`"1"` as `Some(true)`,
/// `"false"`/`"0"` as `Some(false)`, empty or unparseable as `None`.
pub fn deserialize_opt_bool<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    if s.is_empty() {
        return Ok(None);
    }
    match s.to_lowercase().as_str() {
        "true" | "1" => Ok(Some(true)),
        "false" | "0" => Ok(Some(false)),
        _ => Ok(None), // unparseable → treat as not set (None)
    }
}

/// Optional u32 deserializer: parses a string as `u32`, empty or unparseable as `None`.
pub fn deserialize_opt_u32<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    if s.is_empty() {
        return Ok(None);
    }
    s.parse::<u32>()
        .map(Some)
        .map_err(serde::de::Error::custom)
}
