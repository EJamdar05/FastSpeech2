from __future__ import annotations
import json, math
import torch
import numpy as np

try:
    from text.symbols import symbols as _symbols
except ImportError:
    _symbols = None

#load the pop profile from config/pop_noise.json
def load_pop_profile(pop_profile_path):
    with open(pop_profile_path, "r") as f:
        pop_profile = json.load(f)
    return pop_profile

#symbol lookup for phonemes defined under text/symbols.py (returns list of tokens)
def ids_to_tokens(id_seq):
    symbols = []
    if _symbols is None:
        raise ImportError("Could not import text.symbols.")
    for i in id_seq:
        if 0 <= int(i) < len(_symbols):
            symbols.append(_symbols[int(i)])
    return symbols

#convert phoneme tokens to phoneme strings (empty string for non-phonemes)
def tokens_to_phonemes(tokens):
    phonemes = []
    for token in tokens:
        if token.startswith("@"):
            phoneme_split = token[1:]
            #if the token is a silence sound or contains digits, trat as non-phoneme
            if phoneme_split.lower() in ("sp", "sil", "spn") or any(ch.isdigit() for ch in phoneme_split):
                phonemes.append("")
            else:
                phonemes.append(phoneme_split)
        else:
            phonemes.append("")
    return phonemes

#define the decible range for pop noise amplitude (how loud the pop is)
def define_range(a_db_range, bias = 0.1):
    low, high = a_db_range[0], a_db_range[1]
    return low + (high-low) * min(max(bias, 0.0), 1.0)

#inject the pop boise bursts to the mel spectrogram at the start of the phoneme sequence
def inject_pop_noises(mel, phonemes, durations, pop_profile,
                      n_mels, gain = 0.001, occurance_specs = None):
    #ensure a 2d mel spectrogram is present
    if mel is None or mel.ndim != 2:
        return mel
    #get the dimensions if n_mels is not specified
    if n_mels is None:
        n_mels = int(mel.shape[0])

    #time duration of the mel spectrogram
    T = int(mel.shape[1])
    #early exit if empty frame
    if T <= 0:
        return mel

    #torch device and define the index of frequency bins
    device = mel.device
    idx = torch.arange(n_mels, device=device, dtype=mel.dtype)

    #get the frame durations for each token
    durs = np.asarray(durations).astype(int)
    #calculate the start frame of each token, clipped to valid range
    starts = np.clip(np.concatenate([[0], np.cumsum(durs)[:-1]]), 0, max(0, T - 1))
    mel = mel.clone()

    
    for i, ph in enumerate(phonemes):
        #get the pop noise spec for the phoneme
        spec = None

        if occurance_specs is not None and i < len(occurance_specs) and occurance_specs[i]:
            spec = occurance_specs[i]
        if spec is None:
            spec = pop_profile.get(ph, None)
        if not ph or not spec:
            continue
        #start frame
        onset = int(spec.get("onset", spec.get("onset_frame", 0)))
        #how many frames the pop noise lasts
        width = max(1, int(spec.get("width", spec.get("width_frames", 2))))
        #amplitude range in decibles
        a_db = spec.get("a_db", [3.0, 6.0])
        #control the energy bursts across frequency bins (0.0 = flat, 1.0 = tilted)
        tilt = float(spec.get("tilt", 0.5))

        #randomly pick an amplitude value within the specified range
        #essentially get the middle of the range between low and high of a_db
        a_db_val = define_range(a_db) * float(gain)

        #convert decibel to linear scale (db->linear amplitude))
        a_lin = float(10.0 ** (a_db_val / 20.0))

        #alpha for delayed decay over time (dillution of pop noise over time)
        #how much the pop noise will decay over time (shrink/grow)
        if width <= 1:
            alpha = 1.0 
        else:
            alpha = math.exp(math.log(0.5) / (width - 1))


        #frequency and time duration envelopes for the pop noise (decay over freq and time)
        #determine the popnoise growth or decay over time (1 is starting point constant)
        #alpha < 1: decay will occur, alpha = 1: flat, alpha > 1: growth period
        time_env = torch.tensor([alpha ** t for t in range(width)], device=device, dtype=mel.dtype)

        #normlize freq bins to [0, 1] (0 = low freq, 1 = high freq)
        b_norm = idx / max(1, (n_mels - 1))
        #control the tilt of the frequency (take percentage of the freq bin values)
        beta = max(1e-3, tilt) * 3.0
        #build the curve for frequency envelope (exponential decay over freq bins)
        freq_env = torch.exp(-beta * b_norm)

        #build the 2d envelope matrix for pop noise (n_mels x width)
        #transpose the time and freq to obtain pop noise curve
        env = (a_lin - 1.0) * freq_env[:, None] * time_env[None, :]

        #calculate the start and end frame for injecting the pop noise
        s = int(starts[i] + onset)
        e = min(T, s + width)
        if s >= T or e <= 0:
            continue
        frames = e - s
        if frames <= 0:
            continue
        env_slice = env[:, :frames]
        mel[:, s:e] = torch.clamp(mel[:, s:e] * (1.0 + env_slice), min=0.0)

    return mel
