"""Verify session training configuration on the pinned public trainer, without training."""
import json
import os
from pathlib import Path
import subprocess
import sys

import factory_live_train as live


EXPECTED = {
    "SM238-NONE": [22,24,25,26,27,28,29],
    "SM238-HISTORY": [22,24,25,26,27],
    "SM238-GAP": [22,25,26,27,28,29],
    "SM238-BOTH": [22,25,26,27],
    "SM239-NONE": [22,24,25,26,27,28,29],
    "SM239-HISTORY": [22,24,25,26,27],
}


def verify():
    import torch
    import numpy as np
    from expertium.variants import build
    from rwkv import data_processing, extra_inputs
    from scripts.expertium_options import CatchUp

    check = live.check
    torch.set_num_threads(1)
    check(Path(extra_inputs.__file__).resolve().is_relative_to(live.COOL), "Wrong trainer")
    columns = ["sm179_gap","sm179_n10","sm179_n60","sm179_sess_min","sm179_sess_pos","sm179_sess_again"]
    check(list(data_processing.CARD_FEATURE_COLUMNS)[24:] == columns, "Feature layout")
    check(EXPECTED.keys() == live.SESSION_KEEP.keys(), "Arm set")
    for gap in (1799999,1800000,1800001):
        x = extra_inputs.session_values(np.array([0,1000+gap]),np.array([1000,300]),np.array([1,3]))
        for field in columns[-2:]:
            check(bool(x[field][1] > 0) == (gap < 1800000), "Session boundary")

    # Capture the tensor entering the actual encoder. Exiting from the hook
    # avoids running recurrence or generating any prediction.
    class Captured(Exception):
        pass

    reports = {}
    for key,mask in EXPECTED.items():
        protocol,decay,_ = live.prepare(key)
        opts = decay["options"]
        arch = opts["architecture"]
        check(arch["zero_features"] == mask and opts["instant_recall_kappa"] == 1, "Treatment drift")
        catch = CatchUp(opts,protocol["full_run"],protocol["rows"])
        for recurrent in (False,True):
            model = build(arch, rnn=recurrent)
            check(model.card_features_dim == 98, "Unexpected input width")
            if not recurrent:
                report = catch.describe(model)["architecture"]
                live.check_architecture(arch, report)
                try:
                    live.check_architecture(arch, dict(report, name=arch["base"]))
                except ValueError:
                    pass
                else:
                    raise ValueError("Unmasked reload accepted")
            inputs = torch.arange(1,197,dtype=torch.float32).reshape(2,98)
            before = inputs.clone()
            wanted = inputs.clone()
            wanted[:,mask] = 0
            def capture(module,args):
                check(torch.equal(args[0],wanted), f"Encoder mismatch in {key}, recurrent={recurrent}")
                raise Captured
            hook = model.features2card.register_forward_pre_hook(capture)
            try:
                if recurrent:
                    model.step(inputs,{})
                else:
                    model.forward_batch_variant(inputs,[],[],[],[],2)
            except Captured:
                check(torch.equal(inputs,before), "Modified input batch")
            else:
                raise ValueError("Encoder was never called")
            finally:
                hook.remove()
        reports[key] = dict(architecture=report,protocol=live.canonical(protocol),mask=mask)
    print(json.dumps(reports,sort_keys=True))


if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:
        verify()
    else:
        live.source(live.COOL,live.COOL_REV)
        env = live.environment(live.COOL)
        env.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",RWKV_NO_JIT="1",PYTORCH_JIT="0")
        subprocess.run([*live.PY,str(Path(__file__).resolve()),"--worker"],
                       env=env,cwd=live.ROOT,check=True)
