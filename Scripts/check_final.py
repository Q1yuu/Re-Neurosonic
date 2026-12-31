"""Bounded CPU check of the full fresh model on the first training pair. No optimizer."""

import json
import torch

from Src.final import FinalFlow, build_model, load_final
from Src.final_route import grid, REFERENCE
from Src.v7_data import CineV7
from Src.v7_evaluation import spectral


def main():
    torch.set_num_threads(4)
    c = load_final()
    torch.manual_seed(c["training"]["seed"])
    data = CineV7(c["dataset"], [1])
    eeg, audio = (a[None] for a in data[0])
    net = build_model(c)
    flow = FinalFlow(**c["flow"])
    noise = torch.randn_like(audio)
    loss, detail = flow.loss(net, eeg, audio, times=torch.tensor([0.5]), noise=noise, details=True)
    torch.testing.assert_close(detail["target"], audio - noise * flow.noise_scale)
    torch.testing.assert_close(loss, 2 * audio.abs().mean())
    loss.backward()
    norm = net.model.final_layer.linear.weight.grad.norm().item()
    if not (0 < norm < float("inf")):
        raise RuntimeError("Expected a finite nonzero decoder gradient")
    net.zero_grad(set_to_none=True)
    del detail
    calls = []
    wave = flow.generate(
        net.eval(),
        eeg,
        noise,
        **grid(c),
        trace=lambda z, t: calls.append(float(t[0])),
    )
    if (
        len(calls) != (199 if REFERENCE else 201)
        or calls[0] != 0
        or calls[-1] != 1
        or wave.count_nonzero()
    ):
        raise RuntimeError("Unexpected initial trajectory or zero-initialized decoder")
    print(
        json.dumps(
            dict(
                pair=data.pairs[0].tolist(),
                parameters=sum(p.numel() for p in net.parameters()),
                input_shapes=[list(eeg.shape), list(audio.shape)],
                loss=loss.item(),
                decoder_grad=norm,
                calls=len(calls),
                initial_metrics=spectral(wave, audio),
                updates=0,
                accepted=None,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
