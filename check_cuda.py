"""Report actual GPU evidence; optional small tensor/gradient test, never model training."""
import argparse,json,platform,shutil,subprocess,sys
from pathlib import Path
def collect(smoke=False):
    report=dict(platform=platform.platform(),python=sys.version,CUDA_verified=False,model_training=False,physical_calculations=False,full_ALIGNN_DGL_CUDA_qualified=False)
    if shutil.which('nvidia-smi'):
        result=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
        report['nvidia_smi']=result.stdout.strip();report['nvidia_smi_error']=result.stderr.strip();report['nvidia_smi_exit_code']=result.returncode
    else:report['nvidia_smi']='not found'
    try:
        import torch
        report.update(torch_version=torch.__version__,torch_CUDA_runtime=torch.version.cuda,CUDA_available=torch.cuda.is_available(),compiled_architectures=torch.cuda.get_arch_list())
        if torch.cuda.is_available():
            info=torch.cuda.get_device_properties(0);cc=torch.cuda.get_device_capability(0)
            report.update(device_name=info.name,device_memory_bytes=info.total_memory,compute_capability=list(cc),native_arch_in_build=f'sm_{cc[0]}{cc[1]}' in torch.cuda.get_arch_list())
            if smoke:
                x=torch.ones((32,32),device='cuda',requires_grad=True)
                loss=(x@x.T).square().mean();loss.backward();torch.cuda.synchronize()
                report['tensor_and_gradient_smoke_passed']=bool(torch.isfinite(loss).item() and torch.isfinite(x.grad).all().item());report['CUDA_verified']=report['tensor_and_gradient_smoke_passed']
        report['status']='GO_DENSE_TENSOR_SMOKE_ONLY' if report['CUDA_verified'] else 'PENDING_SMOKE_TEST' if report['CUDA_available'] else 'NO_GO_CUDA_UNAVAILABLE'
    except Exception as exc:report.update(status='NO_GO_CUDA_CHECK_FAILED',error=type(exc).__name__+': '+str(exc))
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=Path,default=Path('cuda_diagnostics.json'));args=p.parse_args()
    result=collect(args.smoke);args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    if args.smoke and not result['CUDA_verified']:raise SystemExit(2)
if __name__=='__main__':main()
