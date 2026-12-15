from exp1a_heuristic_11r_code import run_search, OUT_DIR
import json,os
if __name__ == '__main__':
    core,attack,ranking=run_search('fig',max_deltas=25)
    with open(os.path.join(OUT_DIR,'heuristic_11r_fig.json'),'w') as f:
        json.dump(dict(order='fig',best_8r=core,best_11r=attack),f,indent=2)
