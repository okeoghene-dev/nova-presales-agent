# Three-minute buyer demonstration

Start with `python -B main.py --interview`. This offline route uses Python rules and disables links. Use the same synthetic case with `python -B main.py --guided` for local Llama inference if the model is already installed. Leave the booking variable unset.

**Opening question:** If a customer corrects a detail after qualification, should the previous decision survive?

| Stage | Buyer input, one message at a time | What to show |
|---|---|---|
| Discovery | `Analytics` then `We want to see how many leads turn into sales.` | The buyer has a measurable business problem. |
| Scope | `100 employees, 10 sales users` then `next month` | Separate company size from intended users. |
| Pricing | `I would like to see the pricing first.` then `no budget now` | Ten seats produce an illustrative $890 monthly estimate. Declaring no funding completes discovery without earning a budget point. |
| Review | `confirm` then `debug` | 4/6, a local match and no booking offer in interview mode. |
| Correction | `Actually, we're only 5 employees now.` then `confirm` and `debug` | The old decision disappears. Five employees and ten users require clarification. |
| Recovery | `includes contractors` then `confirm` | A new review is approved. The smaller company now scores 2/6 and remains eligible. |
| Close | `quit` | No prospect record was written to a CRM. No meeting or human handoff took place. |

For a decline, run `python -B demo.py`. The final profile is exploring with no funding and scores 1/6. Compare the buyer experience with [B's recorded discovery questions](DISCOVERY_AB.md).
