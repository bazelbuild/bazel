// Copyright 2026 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Procedural macro crate providing `bazel::import!` for importing Rust crates
//! by their Bazel target labels.

use proc_macro::TokenStream;
use quote::quote_spanned;
use syn::parse::{Parse, ParseStream};
use syn::{parse_macro_input, Ident, LitStr, Token};

struct ImportItem {
    label: LitStr,
}

impl Parse for ImportItem {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let label: LitStr = input.parse()?;
        let _: Token![;] = input.parse()?;
        Ok(Self { label })
    }
}

impl ImportItem {
    fn expand(self) -> syn::Result<proc_macro2::TokenStream> {
        let span = self.label.span();
        let crate_name = label::Label::parse(&self.label.value())
            .and_then(|parsed| parsed.crate_name())
            .map_err(|message| syn::Error::new(span, message))?;
        let crate_ident = Ident::new(&crate_name, span);
        Ok(quote_spanned! {span=>
            #[allow(unused_extern_crates)]
            extern crate #crate_ident;
        })
    }
}

struct ImportBlock {
    items: Vec<ImportItem>,
}

impl Parse for ImportBlock {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(Self { items })
    }
}

/// Imports Rust dependency crates using their absolute Bazel target labels.
///
/// Each entry has the form `"<label>";`.
///
/// # Examples
///
/// ```ignore
/// bazel::import! {
///     "//src/rust/util";
///     "//src/rust/common:tracking_allocator";
/// }
/// ```
#[proc_macro]
pub fn import(input: TokenStream) -> TokenStream {
    let block = parse_macro_input!(input as ImportBlock);
    block
        .items
        .into_iter()
        .map(|item| item.expand().unwrap_or_else(syn::Error::into_compile_error))
        .collect::<proc_macro2::TokenStream>()
        .into()
}
