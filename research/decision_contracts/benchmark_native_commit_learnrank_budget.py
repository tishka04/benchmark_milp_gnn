"""Compare the neural and physics ordering over the same proposal budgets."""
import torch
from .benchmark_native_commit_learnrank_fast import OUT,main,ranker,runner

if __name__=="__main__":
    cfg=torch.load(OUT/"ranker.pt",weights_only=True)
    model=ranker()
    model.load_state_dict(cfg["state"])
    model.eval()
    options={"physics64":("physics32",64), "neural64":("neural_fast",64),
             "physics128":("physics32",128), "neural128":("neural_fast",128)}
    main(additional={name:(lambda c,b,r,i,m=m,k=k: runner(c,b,r,i,m,model,cfg["center"],cfg["scale"],k))
                     for name,(m,k) in options.items()})
