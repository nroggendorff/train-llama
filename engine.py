import os
import queue
import time
from collections import deque

import torch
from torch.nn.functional import linear, scaled_dot_product_attention, silu
from transformers import LlamaModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ATTENTION = "shared_key_sdpa"
LENGTH_STEP = 64
PREFILL_TOKENS = 16384
MEMORY_SHARE = 0.6
LONGEST_HOLD = 4
ATTENTION_LAYERS = {"full_attention", "sliding_attention"}


def shared_key_attention(
    module, query, key, value, attention_mask, scaling=None, **kwargs
):
    if attention_mask is None:
        return sdpa_attention_forward(
            module, query, key, value, None, scaling=scaling, **kwargs
        )
    rows, heads, length, size = query.shape
    repeats = heads // key.shape[1]
    return (
        scaled_dot_product_attention(
            query.reshape(rows, key.shape[1], repeats * length, size),
            key,
            value,
            attn_mask=attention_mask.repeat(1, 1, repeats, 1),
            scale=scaling,
        )
        .reshape(rows, heads, length, size)
        .transpose(1, 2)
        .contiguous(),
        None,
    )


ALL_ATTENTION_FUNCTIONS[ATTENTION] = shared_key_attention


def check_supported(model):
    unsupported = (
        set(getattr(model.config.get_text_config(), "layer_types", None) or ())
        - ATTENTION_LAYERS
    )
    if unsupported:
        raise ValueError(
            f"{type(model).__name__} has {', '.join(sorted(unsupported))} layers, but engine.py only caches attention keys and values, so it can't generate with this model. It still works as a scorer (reward_model_id in config.py); RL needs a starting model with attention layers only."
        )


def usable_memory(device):
    return (
        torch.cuda.get_per_process_memory_fraction(device)
        * torch.cuda.mem_get_info(device)[1]
    )


class Episode:
    def __init__(self, prompt, limit, reply_limit, stop_ids, ending_ids):
        self.prompt = prompt
        self.tokens = list(prompt)
        self.limit = limit
        self.reply_limit = reply_limit
        self.stop_ids = stop_ids
        self.ending_ids = ending_ids
        self.replies = []
        self.cached = 0
        self.sampled = 0
        self.ready = True
        self.done = False
        self.finished = False
        self.on_finish = None
        self.start_reply()

    def start_reply(self):
        self.reply_start = len(self.tokens)
        self.ready = True

    def add(self, token):
        self.tokens.append(token)
        self.sampled += 1
        if (
            token in self.stop_ids
            or self.closes_reply(token)
            or len(self.tokens) - self.reply_start >= self.reply_limit
            or len(self.tokens) >= self.limit
        ):
            self.replies.append(slice(self.reply_start, len(self.tokens)))
            self.ready = False
            self.end_reply(token)

    def closes_reply(self, _):
        return False

    def end_reply(self, token):
        self.finish(token in self.ending_ids)

    def finish(self, finished):
        self.done = True
        self.finished = finished
        if self.on_finish:
            self.on_finish(self)


class RowCache:
    def __init__(self, keys, values, rows, columns, fresh=False):
        self.keys, self.values = keys, values
        self.rows, self.columns = rows, columns
        self.fresh = fresh

    def get_seq_length(self, _=0):
        return 0

    def update(self, keys, values, layer, **_):
        self.keys[layer][self.rows, :, self.columns] = keys.transpose(1, 2)
        self.values[layer][self.rows, :, self.columns] = values.transpose(1, 2)
        if self.fresh:
            return keys, values
        return self.read(self.keys[layer]), self.read(self.values[layer])

    def read(self, stored):
        return stored


class SelectedRowCache(RowCache):
    def __init__(self, *arguments, length, **options):
        super().__init__(*arguments, **options)
        self.length = length

    def read(self, stored):
        return stored[self.rows[:, 0], :, : self.length]


def general_decoder(base):
    def decode(tokens, columns, mask, storage, length):
        count = len(tokens)
        return base(
            input_ids=tokens[:, None],
            position_ids=columns[:, None],
            attention_mask=mask,
            cache=RowCache(
                *[[stored[:count, :, :length] for stored in half] for half in storage],
                torch.arange(count, device=tokens.device)[:, None],
                columns[:, None],
            ),
            use_cache=True,
        ).last_hidden_state[:, 0]

    return decode


def llama_decoder(base):
    epsilon, heads = base.config.rms_norm_eps, base.config.num_attention_heads
    weights = [
        (
            layer.input_layernorm.weight,
            layer.self_attn.q_proj.weight,
            layer.self_attn.k_proj.weight,
            layer.self_attn.v_proj.weight,
            layer.self_attn.o_proj.weight,
            layer.post_attention_layernorm.weight,
            layer.mlp.gate_proj.weight,
            layer.mlp.up_proj.weight,
            layer.mlp.down_proj.weight,
        )
        for layer in base.layers
    ]

    def normalize(hidden, weight):
        return hidden * (
            weight * (hidden.float().square().mean(-1, keepdim=True) + epsilon).rsqrt()
        ).to(hidden.dtype)

    def decode(tokens, columns, mask, storage, length):
        count, (_, groups, width, size) = len(tokens), storage[0][0].shape
        cells = (
            torch.arange(count * groups, device=tokens.device).view(count, groups)
            * width
            + columns[:, None]
        ).flatten()
        hidden = base.embed_tokens(tokens)
        cosine, sine = [
            part[..., : size // 2] for part in base.rotary_emb(hidden, columns[:, None])
        ]
        for layer, keys, values in zip(weights, *storage):
            before, query, key, value, out, after, gate, up, down = layer
            normal = normalize(hidden, before)
            first, second = (
                torch.cat([linear(normal, query), linear(normal, key)], dim=-1)
                .view(count, -1, size)
                .chunk(2, dim=-1)
            )
            queries, new_keys = torch.cat(
                [
                    torch.addcmul(first * cosine, second, sine, value=-1),
                    torch.addcmul(second * cosine, first, sine),
                ],
                dim=-1,
            ).split([heads, groups], dim=1)
            keys.view(-1, size).index_copy_(0, cells, new_keys.reshape(-1, size))
            values.view(-1, size).index_copy_(
                0, cells, linear(normal, value).view(-1, size)
            )
            attended = scaled_dot_product_attention(
                queries.reshape(count, groups, -1, size),
                keys[:count, :, :length],
                values[:count, :, :length],
                attn_mask=mask,
            )
            hidden = hidden + linear(attended.reshape(count, -1), out)
            normal = normalize(hidden, after)
            hidden = hidden + linear(
                silu(linear(normal, gate)) * linear(normal, up), down
            )
        return normalize(hidden, base.norm.weight)

    return decode


def choose_decoder(base):
    config = base.config
    return (
        llama_decoder(base)
        if type(base) is LlamaModel
        and config.hidden_act == "silu"
        and not config.attention_bias
        and not config.mlp_bias
        else general_decoder(base)
    )


def sample(logits, uniforms):
    distribution = logits.log_softmax(-1)
    probabilities = distribution.exp()
    cumulative = probabilities.cumsum(-1)
    chosen = (
        (cumulative < uniforms[:, None] * cumulative[:, -1:])
        .sum(-1)
        .clamp(max=logits.shape[1] - 1)
    )
    return chosen, torch.stack(
        [
            distribution.gather(-1, chosen[:, None])[:, 0],
            -(probabilities * distribution).sum(-1),
        ],
        dim=-1,
    )


class Engine:
    def __init__(self, device, temperature, most_rows):
        self.device = device
        self.temperature = temperature
        self.most_rows = most_rows
        self.inbox = queue.SimpleQueue()
        self.statistics = {}

    def _free(self):
        if self.device.type == "cuda":
            return min(
                torch.cuda.mem_get_info(self.device)[0]
                + torch.cuda.memory_reserved(self.device),
                usable_memory(self.device),
            ) - torch.cuda.memory_allocated(self.device)
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

    def _allocate(self, model, count, width):
        config = model.config.get_text_config()
        heads = getattr(config, "num_key_value_heads", None) or (
            config.num_attention_heads
        )
        size = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        row_bytes = (
            2
            * config.num_hidden_layers
            * heads
            * width
            * size
            * torch.finfo(model.dtype).bits
            // 8
        )
        rows = max(
            1, min(count, self.most_rows, int(MEMORY_SHARE * self._free() / row_bytes))
        )
        while True:
            try:
                return [
                    [
                        torch.zeros(
                            rows,
                            heads,
                            width,
                            size,
                            dtype=model.dtype,
                            device=self.device,
                        )
                        for _ in range(config.num_hidden_layers)
                    ]
                    for _ in ("keys", "values")
                ]
            except torch.cuda.OutOfMemoryError:
                if rows == 1:
                    raise
                torch.cuda.empty_cache()
                rows //= 2

    def _copy_rows(self, storage, sources, targets, length):
        if not sources:
            return
        sources, targets = [
            torch.tensor(indices, device=self.device) for indices in (sources, targets)
        ]
        for stored in storage[0] + storage[1]:
            stored[targets, :, :length] = stored[sources, :, :length]

    def _prefill(self, base, storage, rows, indices):
        indices = sorted(
            indices,
            key=lambda index: rows[index].cached - len(rows[index].tokens),
        )
        while indices:
            width = len(rows[indices[0]].tokens) - rows[indices[0]].cached - 1
            count = max(1, PREFILL_TOKENS // width)
            chunk, indices = indices[:count], indices[count:]
            fed = [rows[index].tokens[rows[index].cached : -1] for index in chunk]
            columns = (
                torch.tensor([rows[index].cached for index in chunk])[:, None]
                + torch.arange(width)
            ).clamp(max=storage[0][0].shape[2] - 1)
            length = int(columns.max()) + 1
            fresh = not columns[:, 0].any()
            columns = columns.to(self.device)
            base(
                input_ids=torch.tensor(
                    [tokens + [0] * (width - len(tokens)) for tokens in fed],
                    device=self.device,
                ),
                position_ids=columns,
                attention_mask=(
                    None
                    if fresh
                    else (
                        torch.arange(length, device=self.device) <= columns[:, :, None]
                    )[:, None]
                ),
                cache=SelectedRowCache(
                    *storage,
                    torch.tensor(chunk, device=self.device)[:, None],
                    columns,
                    fresh=fresh,
                    length=length,
                ),
                use_cache=True,
            )
            for index, tokens in zip(chunk, fed):
                rows[index].cached += len(tokens)
            self.statistics["prefill tokens"] += sum(map(len, fed))
            self.statistics["computed tokens"] += len(chunk) * width

    def _admit(self, base, storage, rows, waiting):
        first = len(rows)
        rows += [
            waiting.popleft()
            for _ in range(min(len(waiting), len(storage[0][0]) - first))
        ]
        holders = {id(episode.prompt): index for index, episode in enumerate(rows)}
        self._prefill(
            base,
            storage,
            rows,
            [
                index
                for index in holders.values()
                if index >= first and len(rows[index].prompt) > 1
            ],
        )
        sharing = [
            index
            for index in range(first, len(rows))
            if holders[id(rows[index].prompt)] != index
        ]
        sources = [holders[id(rows[index].prompt)] for index in sharing]
        for index in sharing:
            rows[index].cached = len(rows[index].prompt) - 1
        self._copy_rows(
            storage,
            sources,
            sharing,
            max((rows[index].cached for index in sharing), default=0),
        )

    def _release(self, storage, rows):
        count = sum(not episode.done for episode in rows)
        holes = [index for index in range(count) if rows[index].done]
        movers = [index for index in range(count, len(rows)) if not rows[index].done]
        self._copy_rows(
            storage,
            movers,
            holes,
            max((rows[index].cached for index in movers), default=0),
        )
        for mover, hole in zip(movers, holes):
            rows[hole] = rows[mover]
        del rows[count:]

    def _receive(self, rows):
        while rows and (
            not self.inbox.empty() or not any(episode.ready for episode in rows)
        ):
            start = time.perf_counter()
            episode, result = self.inbox.get()
            self.statistics["idle seconds"] += time.perf_counter() - start
            episode.observe(result)
            if episode.done:
                return

    @torch.no_grad()
    def run(self, model, episodes, seed):
        self.statistics = dict.fromkeys(
            (
                "prefill tokens",
                "sampled tokens",
                "computed tokens",
                "decode steps",
                "idle seconds",
            ),
            0,
        )
        base, head = model.base_model, model.get_output_embeddings()
        decode = choose_decoder(base)
        width = max(episode.limit for episode in episodes)
        for index, episode in enumerate(episodes):
            episode.index = index
        uniforms = 1 - torch.rand(
            len(episodes),
            width,
            generator=torch.Generator(self.device).manual_seed(seed),
            device=self.device,
        )
        records = torch.zeros(len(episodes), width, 2, device=self.device)
        storage = self._allocate(model, len(episodes), width)
        waiting, rows, held = deque(episodes), [], 0

        while waiting or rows:
            self._release(storage, rows)
            if waiting and len(rows) < len(storage[0][0]):
                self._admit(base, storage, rows, waiting)
            self._receive(rows)
            if any(episode.done for episode in rows):
                continue

            pending = [
                index
                for index, episode in enumerate(rows)
                if episode.ready and len(episode.tokens) - episode.cached > 1
            ]
            active = sum(episode.ready for episode in rows) - len(pending)
            if pending and (
                4 * len(pending) >= len(rows) or held >= LONGEST_HOLD or not active
            ):
                self._prefill(base, storage, rows, pending)
                pending, held = [], 0
            held += bool(pending)

            chosen = [
                index
                for index, episode in enumerate(rows)
                if episode.ready and len(episode.tokens) - episode.cached == 1
            ]
            if not chosen:
                continue
            columns = [min(episode.cached, width - 1) for episode in rows]
            length = min(width, (max(columns) // LENGTH_STEP + 1) * LENGTH_STEP)
            active = set(chosen)
            tokens, indices, counts = torch.tensor(
                [
                    (
                        (episode.tokens[-1], episode.index, episode.sampled)
                        if index in active
                        else (0, episode.index, 0)
                    )
                    for index, episode in enumerate(rows)
                ],
                device=self.device,
            ).unbind(1)
            columns = torch.tensor(columns, device=self.device)
            sampled, record = sample(
                head(
                    decode(
                        tokens,
                        columns,
                        torch.where(
                            torch.arange(length, device=self.device)
                            <= columns[:, None],
                            0.0,
                            -torch.inf,
                        ).to(model.dtype)[:, None, None],
                        storage,
                        length,
                    )
                ).float()
                / self.temperature,
                uniforms[indices, counts],
            )
            selected = torch.tensor(chosen, device=self.device)
            records[indices[selected], counts[selected]] = record[selected]
            sampled = sampled.tolist()
            for index in chosen:
                rows[index].cached += 1
                rows[index].add(sampled[index])
            self.statistics["sampled tokens"] += len(chosen)
            self.statistics["computed tokens"] += len(rows)
            self.statistics["decode steps"] += 1

        for episode, record in zip(episodes, records):
            episode.log_probabilities, episode.entropy = record[
                : episode.sampled
            ].unbind(1)
