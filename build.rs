use std::{env, path::PathBuf};

fn main() {
    let sources = PathBuf::from("target/upstream");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let native = env::var_os("ATELIER_NATIVE_BUILD")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/native/cpu"))
        .canonicalize()
        .expect("run native/build-windows.ps1 before building the crate");
    println!("cargo:rerun-if-env-changed=ATELIER_NATIVE_BUILD");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-env=ATELIER_NATIVE_BUILD={}", native.display());

    for (engine, function_re, type_re, var_re) in [
        (
            "llama",
            "llama_(log_set|backend_init|supports_(mmap|mlock)|max_devices|model_(default_params|load_from_(file|splits)|free|size|get_vocab|has_(encoder|decoder)|n_(embd|cls_out))|context_default_params|init_from_model|free|vocab_(n_tokens|is_eog)|tokenize|token_to_piece|encode|decode|synchronize|set_abort_callback|get_(logits_ith|embeddings_ith|embeddings_seq|memory)|memory_clear|pooling_type|n_batch|sampler_(init_greedy|init_dist|sample|free))",
            "llama_(split_mode|pooling_type|flash_attn_type)|ggml_type",
            "LLAMA_.*",
        ),
        (
            "whisper",
            "whisper_(log_set|context_default_params|init_from_(file|buffer)_with_params_no_state|init_state|free(_state)?|is_multilingual|model_ftype|n_vocab|full_(default_params|with_state|n_segments_from_state|lang_id_from_state|get_segment_(t0|t1|text|speaker_turn_next)_from_state|n_tokens_from_state|get_token_data_from_state))",
            "whisper_(sampling_strategy|alignment_heads_preset)",
            "WHISPER_SAMPLE_RATE",
        ),
    ] {
        let source = sources.join(engine);
        let header = source.join(format!("include/{engine}.h"));
        println!("cargo:rerun-if-changed={}", header.display());
        bindgen::Builder::default()
            .header(header.to_str().unwrap())
            .clang_arg(format!("-I{}", source.join("ggml/include").display()))
            .allowlist_function(function_re)
            .allowlist_type(type_re)
            .allowlist_var(var_re)
            .generate_comments(false)
            .dynamic_library_name("Api")
            .dynamic_link_require_all(true)
            .generate()
            .expect("generate bindings to the pinned upstream C header")
            .write_to_file(out.join(format!("{engine}.rs")))
            .unwrap();
    }

    if env::var_os("CARGO_FEATURE_AUDIO_CPP").is_some() {
        let header = PathBuf::from("target/audio-cpp-v0.9.9/include/audiocpp.h");
        println!("cargo:rerun-if-changed={}", header.display());
        bindgen::Builder::default()
            .header(header.to_str().unwrap())
            .allowlist_function("audiocpp_.*")
            .allowlist_var("AUDIOCPP_ABI_VERSION_.*")
            .dynamic_library_name("Api")
            .dynamic_link_require_all(true)
            .generate_comments(false)
            .generate()
            .expect("generate bindings to the official audio.cpp v0.9.9 C header")
            .write_to_file(out.join("audio-cpp.rs"))
            .unwrap();
    }

    // The BEATs asset consumes a deliberately narrow, built native fbank C ABI.
    let fbank_header = "native/kaldi-fbank/bridge.h";
    println!("cargo:rerun-if-changed={fbank_header}");
    bindgen::Builder::default()
        .header(fbank_header)
        .allowlist_function("atelier_fbank_.*")
        .allowlist_type("atelier_fbank_result")
        .dynamic_library_name("Api")
        .dynamic_link_require_all(true)
        .generate_comments(false)
        .generate()
        .expect("generate native fbank C binding")
        .write_to_file(out.join("beats-fbank.rs"))
        .unwrap();

    // The pinned GGML headers use the same device property layout through
    // device_id. Whisper's trailing device capability struct is larger.
    let ggml = sources.join("whisper/ggml/include/ggml-backend.h");
    println!("cargo:rerun-if-changed={}", ggml.display());
    bindgen::Builder::default()
        .header(ggml.to_str().unwrap())
        .allowlist_type("ggml_backend_dev_props")
        .generate_comments(false)
        .generate()
        .expect("generate GGML device properties")
        .write_to_file(out.join("ggml-device.rs"))
        .unwrap();

    let iree = sources.join("iree/runtime/src");
    let include = iree.display();
    for header in ["iree/runtime/api.h", "iree/vm/bytecode/module.h"] {
        println!("cargo:rerun-if-changed={include}/{header}");
    }
    bindgen::Builder::default()
        .header(format!("{include}/iree/runtime/api.h"))
        .header(format!("{include}/iree/vm/bytecode/module.h"))
        .header(format!("{include}/iree/modules/hal/types.h"))
        .clang_arg(format!("-I{include}"))
        .clang_arg("-DIREE_ALLOCATOR_SYSTEM_CTL=iree_allocator_libc_ctl")
        .allowlist_function("iree_(allocator_(libc_ctl|free)|status_(free|format)|hal_(driver_registry_(enumerate|try_create)|driver_(query_available_devices|release|create_device_by_uri)|device_release|buffer_view_(allocate_buffer_copy|release|buffer|shape_rank|shape_dims|element_type|encoding_type|byte_length)|device_transfer_d2h)|runtime_(instance_(options_initialize|options_use_all_available_drivers|create|release|driver_registry|vm_instance)|session_(options_initialize|create_with_device|release|append_module|device|device_allocator)|call_(initialize_by_name|deinitialize|inputs|outputs|invoke))|vm_(bytecode_module_create|module_(release|name|signature|lookup_function_by_ordinal)|function_(name|signature)|list_(resize|size|set_value|get_variant_assign|get_buffer_view_retain|set_buffer_view_retain)))")
        .allowlist_type("iree_(vm_(value_type_t|function_linkage_e)|hal_(buffer_usage_bits_t|memory_type_bits_t|encoding_types_t|element_types_t))")
        .allowlist_var("IREE_(VM_VALUE_TYPE_.*|STATUS_CODE_MASK|HAL_(ELEMENT_TYPE_.*|ENCODING_TYPE_.*|BUFFER_USAGE_DEFAULT|MEMORY_TYPE_DEVICE_LOCAL)|TIMEOUT_INFINITE_FUTURE)")
        .generate_comments(false)
        .generate()
        .expect("generate IREE runtime bindings")
        .write_to_file(out.join("iree.rs"))
        .unwrap();
    for (directory, name) in [
        ("iree/runtime/src/iree/runtime", "iree_runtime_unified"),
        // IREE adds its MASM ELF thunks to this library outside the unified
        // target's object list on MSVC.
        (
            "iree/runtime/src/iree/hal/local/elf",
            "iree_hal_local_elf_arch",
        ),
        ("iree/build_tools/third_party/flatcc", "flatcc_parsing"),
        ("iree/build_tools/third_party/printf", "printf_printf"),
    ] {
        let directory = native.join(directory);
        println!(
            "cargo:rerun-if-changed={}",
            directory.join(format!("{name}.lib")).display()
        );
        println!("cargo:rustc-link-search=native={}", directory.display());
        println!("cargo:rustc-link-lib=static={name}");
    }
    for system in ["advapi32", "psapi", "dbghelp", "synchronization"] {
        println!("cargo:rustc-link-lib={system}");
    }
}
