//! Emulation for different browsers.

pub mod chrome;
pub mod firefox;
pub mod opera;
pub mod safari;

use typed_builder::TypedBuilder;
use wreq::{
    header::{HeaderMap, HeaderName, HeaderValue, ACCEPT, ACCEPT_LANGUAGE, USER_AGENT},
    http2::{
        Http2Options, Priorities, Priority, PseudoId, PseudoOrder, SettingId, SettingsOrder,
        StreamDependency, StreamId,
    },
    tls::{
        compress::CertificateCompressor, AlpnProtocol, AlpsProtocol, ExtensionType, KeyShare,
        TlsOptions, TlsVersion,
    },
    Group,
};

use super::{
    compress::{BrotliCompressor, ZlibCompressor, ZstdCompressor},
    Emulation, Platform,
};

fn build_standard_emulation(
    group: &'static str,
    tls_options: TlsOptions,
    http2_options: Option<Http2Options>,
    default_headers: Option<HeaderMap>,
) -> wreq::Emulation {
    let mut builder = wreq::Emulation::builder().tls_options(tls_options);

    if let Some(http2_options) = http2_options {
        builder = builder.http2_options(http2_options);
    }

    if let Some(headers) = default_headers {
        builder = builder.headers(headers);
    }

    builder.build(Group::new(group))
}
