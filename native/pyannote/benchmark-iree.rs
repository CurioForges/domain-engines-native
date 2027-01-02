use super::*;
use std::{fs,io::Write,path::PathBuf,time::Instant};
fn ms(t:Instant)->f64{t.elapsed().as_secs_f64()*1000.0}
#[test]
#[ignore]
fn benchmark_pyannote_same_window(){
 let p=PathBuf::from(std::env::var("OVERLAP_BENCH_DIR").unwrap());
 let mode=std::env::var("OVERLAP_BENCH_MODE").unwrap();
 let label=std::env::var("OVERLAP_BENCH_LABEL").unwrap_or_else(|_|mode.clone());
 let count:usize=std::env::var("OVERLAP_BENCH_COUNT").unwrap_or("23".into()).parse().unwrap();
 let uri=if mode=="cpu"{"local-sync://"}else if mode=="task"{"local-task://"}else{"vulkan://5140694e-8dfc-a352-9d37-cbcdb13990fa"};
 let driver_name=uri.split_once("://").unwrap().0;
 let model=if mode=="vulkan"{"vulkan.vmfb"}else{"cpu.vmfb"};
 let input=fs::read(p.parent().unwrap().join("mixed-exact.f32")).unwrap();
 let reference=fs::read(p.parent().unwrap().join("mixed-exact.ref")).unwrap();
 assert_eq!(input.len(),160000*4);
 let host=HostBufferView{shape:vec![1,1,160000],element_type:FLOAT_32,encoding_type:DENSE_ROW_MAJOR,bytes:input};
 let mut out=fs::File::create(p.join(format!("{label}-iterations.csv"))).unwrap();
 writeln!(out,"iteration,warmup,upload_ms,invoke_completed_ms,read_ms,release_ms,total_ms,max_abs_score_diff,argmax_mismatch").unwrap();
 let t=Instant::now();
 let backend=Iree::new().unwrap();
 let instance_ms=ms(t);
 let t=Instant::now();
 let driver=backend.0.driver(driver_name).unwrap();
 let mut device=ptr::null_mut();
 status("create device",unsafe{raw::iree_hal_driver_create_device_by_uri(driver.0,string_view(uri),allocator(),&mut device)}).unwrap();
 let device=HalDevice(device);
 let device_ms=ms(t);
 let t=Instant::now();
 let archive=fs::read(p.join(model)).unwrap().into_boxed_slice();
 let archive_read_ms=ms(t);
 let t=Instant::now();
 let mut pointer=ptr::null_mut();
 status("bytecode module create",unsafe{raw::iree_vm_bytecode_module_create(raw::iree_runtime_instance_vm_instance(backend.0.pointer),raw::iree_vm_bytecode_module_flags_e_IREE_VM_BYTECODE_MODULE_FLAG_NONE,byte_span(&archive),raw::iree_allocator_t{self_:ptr::null_mut(),ctl:None},allocator(),&mut pointer)}).unwrap();
 let module=Rc::new(Module{pointer,instance:backend.0.clone(),archive});
 let bytecode_ms=ms(t);
 let t=Instant::now();
 let mut parameters=MaybeUninit::uninit();
 unsafe{raw::iree_runtime_session_options_initialize(parameters.as_mut_ptr())};
 let parameters=unsafe{parameters.assume_init()};
 let mut pointer=ptr::null_mut();
 status("session create",unsafe{raw::iree_runtime_session_create_with_device(backend.0.pointer,&parameters,device.0,allocator(),&mut pointer)}).unwrap();
 let session=Rc::new(Session{pointer,_module:module.clone(),_driver:driver.clone()});
 let session_create_ms=ms(t);
 let t=Instant::now();
 status("append module",unsafe{raw::iree_runtime_session_append_module(session.pointer,module.pointer)}).unwrap();
 let session_append_ms=ms(t);
 let context=Context(session.clone());
 let mut stages=fs::File::create(p.join(format!("{label}-stages.csv"))).unwrap();
 writeln!(stages,"stage,ms\ninstance_init,{instance_ms}\ndevice_create,{device_ms}\narchive_read,{archive_read_ms}\nbytecode_module,{bytecode_ms}\nsession_create,{session_create_ms}\nmodule_append,{session_append_ms}").unwrap();
 stages.flush().unwrap();
 println!("BENCH {label} uri {uri} archive={model} device_init={device_ms:.3} module_append={session_append_ms:.3}");
 for i in 0..count{
  let total=Instant::now();
  let t=Instant::now();
  let view=context.upload(&host).unwrap();
  let upload_ms=ms(t);
  // The exact synchronous VM export executes async implementation and awaits
  // its signal fence before returning (verified independently in HAL IR).
  let t=Instant::now();
  let mut invocation=MaybeUninit::uninit();
  status("call init",unsafe{raw::iree_runtime_call_initialize_by_name(session.pointer,string_view("module.main_graph"),invocation.as_mut_ptr())}).unwrap();
  let mut invocation=Invocation(unsafe{invocation.assume_init()});
  let inputs=unsafe{raw::iree_runtime_call_inputs(&invocation.0)};
  status("list resize",unsafe{raw::iree_vm_list_resize(inputs,1)}).unwrap();
  Context::set_buffer(inputs,0,&view).unwrap();
  status("invoke",unsafe{raw::iree_runtime_call_invoke(&mut invocation.0,0)}).unwrap();
  let outputs=unsafe{raw::iree_runtime_call_outputs(&invocation.0)};
  assert_eq!(unsafe{raw::iree_vm_list_size(outputs)},1);
  let Value::Buffer(buffer)=context.output(outputs,0).unwrap() else {panic!("buffer")};
  let infer_ms=ms(t);
  assert_eq!(buffer.shape(),[1,589,7]);
  let t=Instant::now();
  let bytes=buffer.read_bytes().unwrap();
  let read_ms=ms(t);
  let t=Instant::now();
  drop(buffer);drop(invocation);drop(view);
  let release_ms=ms(t);
  let total_ms=ms(total);
  let diff=bytes.chunks_exact(4).zip(reference.chunks_exact(4)).map(|(a,b)|(f32::from_le_bytes(a.try_into().unwrap())-f32::from_le_bytes(b.try_into().unwrap())).abs()).fold(0.0f32,f32::max);
  let argmax=|block:&[u8]|block.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).enumerate().max_by(|a,b|a.1.total_cmp(&b.1)).unwrap().0;
  let wrong=bytes.chunks_exact(28).zip(reference.chunks_exact(28)).filter(|(a,b)|argmax(a)!=argmax(b)).count();
  assert_eq!(wrong,0);
  assert_eq!(bytes.len(),reference.len());
  fs::write(p.join(format!("{label}-{i:02}.output.f32")),bytes).unwrap();
  writeln!(out,"{i},{},{upload_ms:.6},{infer_ms:.6},{read_ms:.6},{release_ms:.6},{total_ms:.6},{diff},{wrong}",i<3).unwrap();
  out.flush().unwrap();
  println!("{label} {i:02} upload {upload_ms:.3} invoke {infer_ms:.3} read {read_ms:.3} release {release_ms:.3} total {total_ms:.3}");
 }
 let t=Instant::now();
 drop(context);drop(session);drop(module);drop(device);drop(driver);drop(backend);
 let unload_ms=ms(t);
 writeln!(stages,"unload,{unload_ms:.6}").unwrap();
 println!("{label} unload {unload_ms:.3}ms");
}
