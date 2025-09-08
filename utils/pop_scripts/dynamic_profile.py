import torch
import numpy as np

# define the phoneme types 
VOICED = {"B", "D", "G", "JH"}
STOPS = {"P", "B", "T", "D", "K", "G", "CH", "JH"}

# extract a time window from the mel spectrogram
def _window(mel, start, end, pad=2):
    # total time frames
    T = mel.shape[1]

    # start index and end index (cannot be 0 or exceed the mel length)
    s = max(0, start - pad)
    e = min(T, end + pad)
    return mel[:, s:e]

# determine the brightness tilt (how high or low the energy is across the freq bin)
def brightness_tilt(window):

    # early exit if empty
    if window.numel() == 0:
        return 0.0
    
    # measure the features withoput tracking gradients
    with torch.no_grad():
        # take an average of the time frames as frequency bins
        # 1d vector of energy across frequency bins
        row = window.mean(dim=1).clamp_min(1e-6).log()

        # number of frequency bins
        n = row.shape[0]
        #normalized frequency bin index [0, 1]
        x = torch.linspace(0, 1, n, device=window.device)

        # center the data for linear regression to find the tilt (slope)
        vx = x - x.mean()
        # calculate the slope for a linear fit (least squares)
        slope = (vx * (row - row.mean())).sum() / (vx.pow(2).sum() + 1e-6)

        # return the slope and clamp value to be non-negative (ignore negative slope)
        return float(slope.clamp_min(0.0))

# measure how loud the energy is in the segment compared to the surroundings    
def energy_contrast(mel, s, e):

    #early exit if boundaries are invalid
    if e <= s:
        return 0.0
    
    with torch.no_grad():
        # sice out the frequency bins and only take the time frames from s to e
        # and average the energy frequency bins
        core = mel[:, s:e].mean()

        # go 4 frames to the left and right to get the context energy
        # else use the core energy if out of bounds
        if s > 0:
            left = mel[:, max(0, s-4):s].mean()
        else:
            left = core
        if e < mel.shape[1]:
            right = mel[:, e:min(mel.shape[1], e+4)].mean()
        else:
            right = core
        
        # average the left and right context energy
        ctx = 0.5 * (left + right)

        # return the contrast between core and context (clamp to be non-negative)
        # divide by a small value to avoid division by zero and subtract 1.0 to center around 0.0
        return float((core/ (ctx+ 1e-6) - 1.0).clamp_min(0.0))

# create the pop noise occurances based on the phoneme sequence and durations
def create_occurances(phonemes, durations, mel, starts, base_profile,
                      limits = dict(a_db = [0.2, 0.9], width = [1, 3], tilt = [0.8, 2.2])):
    
    # total frames
    T = int(mel.shape[1])

    # occurance specs for each phoneme
    # list of dict for each phoneme in the sequence
    # containing {"onset", "width", "a_db", "tilt"}
    occurances = []
    for _ in phonemes:
        occurances.append({})
    
    # loop through each phoneme and determine the pop noise specs
    for i, ph in enumerate(phonemes):

        # if no phoneme or not a STOP consonant, skip it
        if not ph or ph not in STOPS:
            continue
        
        # get the duration of the phoneme
        if i < len(durations):
            dur = int(durations[i])
        # else use a default of 1 frame
        else:
            dur = 1
        
        # get the start frame of the phoneme
        s = int(starts[i])
        # get the base profile width if available
        # else use a default of 2 frames
        base_width = int(base_profile.get(ph, {}).get("width", 2))
        # end frame based on the base width
        e = min(T, s + max(1, base_width))

        # extract the window, brightness tilt and energy contrast of the segment
        window = _window(mel, s, e, pad=2)
        tilt_value = brightness_tilt(window)
        contrast_value = energy_contrast(mel, s, e)

        # determine the width of the pop noise burst
        # based on the phoneme duration
        if dur <= 1:
            width = 1
        elif dur == 2:
            width = 2
        else:
            width = 3
        # determine the width and clamp to defined limits
        width = int(max(limits["width"][0], min(limits["width"][1], width)))

        # 1.6 baseline and compression factor of 0.5
        # due to tilt value possibly being below 1.0
        tilt_value = 1.6 + 0.5 * tilt_value
        # clamp the tilt value to defined limits
        tilt_value = float(max(limits["tilt"][0], min(limits["tilt"][1], tilt_value)))

        # determine midpoint for the audio to prevent too soft or too loud pops
        # starting with a base of 0.45 and adjust by the contrast value * 0.15
        # add a small bias of 0.05 for the first phoneme to avoid too      
        a_mids = 0.45 - 0.15 * contrast_value + (0.05 if i == 0 else 0.0)
        # reduce the amplitude for voiced consonants to avoid being too loud
        if ph in VOICED:
            a_mids -= 0.05
        # clamp the midpoint to defined limits
        a_mids = float(max(limits["a_db"][0], min(limits["a_db"][1], a_mids)))

        # define the low and high amplitude range around the midpoint
        # with a small range of +/- 0.1
        a_lows, a_highs = a_mids - 0.1, a_mids + 0.1
        a_lows = float(max(limits["a_db"][0], a_lows))
        a_highs = float(min(limits["a_db"][1], a_highs))

        # determine the onset frame within the phoneme duration
        if ph in VOICED:
            onset = 1   
        else:
            onset = 0
        
        occurances[i] = {
            "onset": onset,
            "width": width,
            "a_db": [a_lows, a_highs],
            "tilt": tilt_value
        }
    return occurances


    