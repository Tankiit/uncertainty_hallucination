
from __future__ import annotations

                                                      
                                                                            
                                                                           
                                                          
                                                         
                                                                     
                                                                      


                                                                             
ABLATIONS = {
                                                               
    "random_sense": "select sense uniformly at random (mechanism check: "
                    "context selection must beat random reassignment)",
    "freq_matched_poly": "run the pipeline on a frequency-matched set of "
                         "MONOsemous tokens declared 'polysemous' (placebo: "
                         "gains must vanish)",
    "shared_vs_retrained_head": "mass head trained on fixed frame vs "
                                "retrained under context frame",
}

                                                                             
CLAIMS = {
    "C1_surgical": "AUROC / separation-ratio gain of context-W over fixed-W "
                   "is significantly positive on Stratum P and ~zero on "
                   "Stratum M (paired bootstrap over positions).",
    "C2_alignment": "context-W passes the redundancy_screen vs a correctness "
                    "probe on Stratum P where fixed-W is weakest (the "
                    "aligned-but-non-redundant claim, deferral-line bar).",
    "C3_mechanism": "context-W beats random_sense ablation; placebo gains "
                    "vanish (freq_matched_poly).",
    "C4_size_control": "C1 holds for BOTH raw W and size-controlled W_basecoef "
                       "(closes the 'the ruler moved' objection).",
}


def main():
    raise NotImplementedError(
        "Driver skeleton: wire model/tokenizer + substrate, then follow the "
        "run order in the module docstring. All machinery is in rsuq.*; "
        "this file should stay < 200 lines — if it grows, the abstraction "
        "leaked and the fix belongs in the library."
    )


if __name__ == "__main__":
    main()
