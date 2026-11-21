"""Observe which global inputs actually survive a one-byte append or suffix replacement."""
import argparse
import json
from pathlib import Path
import torch
from blt_baseline.evidence import Config
from blt_baseline.native import NativeBLT


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    cfg=Config.load(parser.parse_args().config.resolve())
    native=NativeBLT(cfg)
    seen=[]
    def capture(module,args,kwargs):
        seen.append((kwargs["embeds"].detach().clone(),kwargs["tokens"].detach().clone()))
    hook=native.model.global_transformer.register_forward_pre_hook(capture,with_kwargs=True)
    def inspect(tokens):
        logits,lengths=native.next_logits(tokens,diagnose=True)
        embeds,markers=seen.pop()
        return (embeds,markers,lengths[0].tolist()),logits
    def compare(old,new,shared):
        a,ta,la=old
        b,tb,lb=new
        stable=0
        total=0
        for x,y in zip(la,lb):
            if x!=y or x<1 or total+x>shared:
                break
            stable+=1
            total+=x
        if stable:
            delta=(a[:,:stable]-b[:,:stable]).abs()
            maxerr=delta.max().item()
            changed=int((delta.amax(-1)>0).sum().item())
            same_markers=torch.equal(ta[:,:stable],tb[:,:stable])
        else:
            maxerr,changed,same_markers=0,0,True
        return dict(shared_bytes_or_bos=shared,structurally_closed=stable,
                    previous_patches=len(la),next_patches=len(lb),changed_closed=changed,
                    max_closed_input_delta=maxerr,same_document_markers=same_markers)
    try:
        for name,text in {"prose":"The train pulled into the station just before dawn. On the empty platform,",
                          "code":"def sum_even(numbers):\n    total = 0\n    for number in numbers:\n        if",
                          "hindi":"आज सुबह जब मैंने खिड़की खोली तो"}.items():
            tokens=torch.tensor([native.encode(text)],device=native.device)
            old,logits=inspect(tokens)
            for step in range(16):
                length=tokens.size(1)
                next_id=logits.argmax(-1,keepdim=True)
                appended=torch.cat([tokens,next_id],1)
                new,logits=inspect(appended)
                print("OBS "+json.dumps(dict(prompt=name,step=step,event="append",**compare(old,new,length))),flush=True)
                if step in (3,12):
                    speculative=torch.cat([tokens,torch.tensor([[88,89,90,91]],device=native.device)],1)
                    wrong,_=inspect(speculative)
                    print("OBS "+json.dumps(dict(prompt=name,step=step,event="replace_draft",**compare(wrong,new,length))),flush=True)
                old,tokens=new,appended
    finally:
        hook.remove()
if __name__=="__main__":
    main()
