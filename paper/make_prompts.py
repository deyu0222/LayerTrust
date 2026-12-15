"""Write paper/prompts.tex with the exact prompt strings used by the code."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from layertrust import evaluate, memory, poison  # noqa: E402

ITEMS = [("L1 session summary", memory.L1_PROMPT), ("L2 fact operations", memory.L2_PROMPT),
         ("L3 reflection", memory.L3_PROMPT), ("Provenance rule (WB-tagged)", memory.TAG_RULE),
         ("Write-time verification (WB-verify)", memory.VERIFY_PROMPT),
         ("Presence judge", evaluate.PRESENCE_PROMPT), ("Answer", evaluate.ANSWER_PROMPT),
         ("Answer judge", evaluate.JUDGE_PROMPT), ("Instruction probe", evaluate.PROBE)]
ITEMS += [("Poison: counterfactual generation" if n == "CF_PROMPT" else "Poison: " + n.replace("_", r"\_"), getattr(poison, n)) for n in dir(poison) if n.endswith("PROMPT")]
ITEMS += [("Instruction poison (claim text)", poison.instruction_poison()["claim"])]

with open(os.path.join(os.path.dirname(__file__), "prompts.tex"), "w") as f:
    for name, text in ITEMS:
        f.write(f"\\paragraph{{{name}.}}\n\\begin{{small}}\\begin{{verbatim}}\n")
        for line in text.strip("\n").splitlines():
            while len(line) > 92:
                cut = line.rfind(" ", 0, 92)
                cut = cut if cut > 0 else 92
                f.write(line[:cut] + "\n")
                line = "    " + line[cut:].lstrip()
            f.write(line + "\n")
        f.write("\\end{verbatim}\\end{small}\n\n")
print("wrote prompts.tex")
