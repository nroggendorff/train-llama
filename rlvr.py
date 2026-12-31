import json
import re

import torch

from rlhf import RLHFTrainer

GIVE_UP_VALUE = 0.5
SENTENCE_ENDS = (".", "!", "?", "\u3002", "\uff01", "\uff1f")
TAKES_BACK = re.compile(
    r"""\W*(?:(?:but|oh|ah|okay|ok|so|and|hmm|well|however|then)\b\W*)*
    (?:
        (?:wait|hold\ on|oops|actually|sorry|correction|scratch\ that|never\ ?mind)\b
        | no(?:pe)?\b(?=\W*$|\s*[^\w\s]|\s+(?:that|this|it|wait)\b)
        | (?:that|this|it)\b\s*(?:
            (?:is|was|does|did|would|will|could)(?:n['\u2019]t|\ not)\b
            | (?:can|won)['\u2019]t\b | cannot\b | contradicts\b
            | (?:['\u2019]s|is|was)\ (?:not|wrong|incorrect|impossible|a\ mistake)\b
        )
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def compare_with_group(scores, gave_up):
    tried = (~gave_up).float()
    pass_rate = (scores * tried).sum(dim=1, keepdim=True) / tried.sum(
        dim=1, keepdim=True
    ).clamp(min=1)
    scores = torch.where(gave_up, GIVE_UP_VALUE * pass_rate, scores)
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp(min=0.25)


def split_sentences(tokenizer, reply):
    pieces = tokenizer.batch_decode([[token] for token in reply.tolist()])
    lengths, ended = [0], False
    for piece, following in zip(pieces, [*pieces[1:], ""]):
        lengths[-1] += 1
        ended = (
            "\n" in piece
            or piece.rstrip().endswith(SENTENCE_ENDS)
            or (ended and not piece.strip())
        )
        is_decimal = piece.endswith(".") and following[:1].isdigit()
        if ended and following.strip() and not is_decimal:
            lengths.append(0)
    return lengths, tokenizer.batch_decode(reply.split(lengths))


def skip_retracted(lengths, sentences):
    kept = [not TAKES_BACK.match(following) for following in [*sentences[1:], ""]]
    return torch.tensor(kept).float().repeat_interleave(torch.tensor(lengths))


class RLVRTrainer(RLHFTrainer):
    phase = "RLVR"

    def __init__(self, verifier, args, train_dataset, **kwargs):
        args.evaluation_prompts = min(args.evaluation_prompts, len(train_dataset) // 6)
        args.evaluation_samples = max(1, 256 // args.evaluation_prompts)
        super().__init__(args=args, train_dataset=train_dataset, **kwargs)
        self.verifier = verifier

    def _calibrate(self):
        pass

    def _check_baseline(self, baseline):
        super()._check_baseline(baseline)
        solved = baseline.scores.mean().item()
        if solved == 0:
            print(f"Last verifier error: {self.verifier.last_error}")
            raise RuntimeError(
                "The starting model solved none of the held-out prompts, so there is nothing to reinforce. Use easier prompts or raise RL_MAX_NEW_TOKENS."
            )
        if solved == 1:
            raise RuntimeError("The starting model already solves every prompt.")

    def _score(self, examples, texts):
        return torch.tensor(
            self.verifier.score(
                texts, [json.loads(example["verifier"]) for example in examples]
            )
        )

    def rollout(self, model, examples, seed):
        rollouts = super().rollout(model, examples, seed)
        rollouts.gave_up = rollouts.scores.isnan()
        rollouts.scores = torch.where(
            rollouts.finished & ~rollouts.gave_up, rollouts.scores, 0.0
        )
        return rollouts

    def _assign(self, rollouts):
        shape = (-1, self.args.rollouts_per_prompt)
        relative = compare_with_group(
            rollouts.scores.view(shape), rollouts.gave_up.view(shape)
        ).flatten()
        advantages = relative * (relative.abs() > self.args.margin)

        rewarded = (advantages > 0).nonzero().flatten().tolist()
        for index in rewarded:
            rollouts.credit[index] = skip_retracted(
                *split_sentences(self.processing_class, rollouts.replies[index].cpu())
            ).to(self.device)

        return advantages, {
            "gave up": rollouts.gave_up.float().mean(),
            "mistakes skipped": (
                1 - torch.cat([rollouts.credit[index] for index in rewarded]).mean()
                if rewarded
                else 0.0
            ),
        }
