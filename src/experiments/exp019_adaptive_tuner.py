import sys
import os
import numpy as np
import scipy.signal
import scipy.io.wavfile
import matplotlib.pyplot as plt
import librosa

# Add the project root to the python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.signals import harmonic_stack
from src.representations.stft import compute_stft
from src.representations.acf import compute_acf
from src.representations.cepstrum import compute_cepstrum
from src.metrics.similarity import cosine_similarity
from src.experiments.exp017_adaptive_routing import estimate_pitch_acf, estimate_pitch_cepstrum, estimate_pitch_stft, hybrid_pitch_estimate
from src.experiments.exp018_meta_representation import extract_frame_features

# Save helper for WAV audio
def save_wav(path, data, sr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Clip and convert float32 to int16
    data_int16 = np.clip(data * 32767.0, -32768.0, 32767.0).astype(np.int16)
    scipy.io.wavfile.write(path, sr, data_int16)

# Vowel Formant Filter (simulates human vocal tract resonant peaks)
def apply_formants(f_profile, phases_k, k):
    # Formants: F1 = 600 Hz (vowel 'ah' first formant), F2 = 1800 Hz (vowel 'ah' second formant)
    freq_k = k * f_profile
    amp_k = 1.0 * np.exp(-(freq_k - 600.0)**2 / (2 * 150.0**2)) + 0.6 * np.exp(-(freq_k - 1800.0)**2 / (2 * 250.0**2))
    # Baseline + 1/k standard decay
    return (0.1 + amp_k) / k

def run_adaptive_tuner_prototype():
    print("=" * 60)
    print("RUNNING PROTOTYPE V1: ADAPTIVE TUNER (EXPERIMENT 019)")
    print("=" * 60)
    
    sr = 22050
    hop = 512
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 1. Synthesize Singing Voice: glide from 220 Hz (A3) to 440 Hz (A4) with 6 Hz vibrato
    print("Synthesizing vowel singing voice (portamento + vibrato)...")
    f_profile = np.zeros_like(t)
    # Portamento sweep
    f_profile = 220.0 + (440.0 - 220.0) * t / duration
    # Add 6 Hz vibrato with 15 Hz depth
    f_profile += 15.0 * np.sin(2 * np.pi * 6.0 * t)
    
    clean_sig = np.zeros_like(t)
    for k in range(1, 6):
        phases_k = 2 * np.pi * np.cumsum(k * f_profile) / sr
        amp_k = apply_formants(f_profile, phases_k, k)
        clean_sig += amp_k * np.sin(phases_k)
        
    # Apply envelope
    env = np.ones_like(t)
    attack_len = int(0.15 * sr)
    env[:attack_len] = np.linspace(0.0, 1.0, attack_len)
    release_len = int(0.2 * sr)
    env[-release_len:] = np.linspace(1.0, 0.0, release_len)
    clean_sig *= env
    
    # Peak normalize
    clean_sig /= np.max(np.abs(clean_sig))
    
    # Save clean source
    save_wav(os.path.join(project_root, "results", "audio", "source_clean.wav"), clean_sig, sr)
    
    # 2. Create the Vocal Conditions
    print("Generating vocal perturbation classes...")
    conditions = {}
    
    # Clean
    conditions["clean"] = clean_sig.copy()
    
    # Noisy (std dev = 0.15)
    np.random.seed(42)
    conditions["noisy"] = clean_sig + np.random.normal(0, 0.15, size=clean_sig.shape)
    save_wav(os.path.join(project_root, "results", "audio", "source_noisy.wav"), conditions["noisy"], sr)
    
    # Filtered (lowpass at 600 Hz - removes overtones and second formant)
    b, a = scipy.signal.butter(4, 600.0 / (sr / 2), btype='low')
    conditions["filtered"] = scipy.signal.filtfilt(b, a, clean_sig)
    conditions["filtered"] /= np.max(np.abs(conditions["filtered"]))
    save_wav(os.path.join(project_root, "results", "audio", "source_filtered.wav"), conditions["filtered"], sr)
    
    # Distorted (harsh hard-clipping)
    dist = np.clip(clean_sig, -0.2, 0.2)
    conditions["distorted"] = dist / np.max(np.abs(dist))
    save_wav(os.path.join(project_root, "results", "audio", "source_distorted.wav"), conditions["distorted"], sr)
    
    # -----------------------------------------------------------------
    # Step 3: Train the Meta-Representation Layer dynamically
    # -----------------------------------------------------------------
    print("Training the Meta-Representation layer on the fly...")
    X_train = []
    Y_train = []
    
    # We generate a fast training sweep
    training_frequencies = [261.63, 329.63, 392.00, 440.00] # C4, E4, G4, A4
    for i, f0 in enumerate(training_frequencies):
        # Generate clean harmonic stack with formants
        clean_tr = np.zeros_like(t[:int(sr * 1.5)])
        t_tr = t[:int(sr * 1.5)]
        for k in range(1, 6):
            phases_k = 2 * np.pi * np.cumsum(k * f0 * np.ones_like(t_tr)) / sr
            amp_k = apply_formants(f0 * np.ones_like(t_tr), phases_k, k)
            clean_tr += amp_k * np.sin(phases_k)
        clean_tr /= np.max(np.abs(clean_tr))
        
        np.random.seed(100 + i)
        # Add noise
        noisy_tr = clean_tr + np.random.normal(0, 0.1, size=clean_tr.shape)
        
        num_tr_frames = (len(clean_tr) - 4096) // hop + 1
        
        prev_p_acf = f0
        prev_c_0_smooth = -13.6
        prev_stft_ratio = 0.25
        
        for n in range(num_tr_frames):
            start = n * hop
            end = start + 4096
            n_frame = noisy_tr[start:end] * np.hanning(4096)
            
            acf = compute_acf(n_frame)
            cep = compute_cepstrum(n_frame)
            stft_mag = compute_stft(n_frame, sr)
            
            x_feat, p_acf, p_cep, p_stft, c_acf, c_cep, c_stft, c_0_smooth, ratio_stft = extract_frame_features(
                acf, cep, stft_mag, sr, prev_p_acf, prev_c_0_smooth, prev_stft_ratio, 
                np.fft.rfftfreq(2048, d=1/sr), 
                np.argmin(np.abs(np.fft.rfftfreq(2048, d=1/sr) - 80)),
                np.argmin(np.abs(np.fft.rfftfreq(2048, d=1/sr) - 1000)),
                int(sr/1000), int(sr/80)
            )
            
            prev_p_acf = p_acf
            prev_c_0_smooth = c_0_smooth
            prev_stft_ratio = ratio_stft
            
            e_acf = abs(p_acf - f0)
            e_cep = abs(p_cep - f0)
            e_stft = abs(p_stft - f0)
            
            w_acf_opt = 1.0 / (e_acf + 1.0)
            w_cep_opt = 1.0 / (e_cep + 1.0)
            w_stft_opt = 1.0 / (e_stft + 1.0)
            
            sum_w = w_acf_opt + w_cep_opt + w_stft_opt
            y_target = [w_acf_opt / sum_w, w_cep_opt / sum_w, w_stft_opt / sum_w]
            
            X_train.append(x_feat)
            Y_train.append(y_target)
            
    W = np.linalg.pinv(np.array(X_train)) @ np.array(Y_train)
    print("Meta-Representation training complete.")
    
    # -----------------------------------------------------------------
    # Step 4: Run the Autotuning & Comparative Routing Simulation
    # -----------------------------------------------------------------
    # Processing block parameters
    win_size = 8192
    hop_size = 1024
    
    # Pre-calculate frequency indices
    freqs = np.fft.rfftfreq(2048, d=1/sr)
    min_bin = np.argmin(np.abs(freqs - 80))
    max_bin = np.argmin(np.abs(freqs - 1000))
    min_lag = int(sr / 1000)
    max_lag = int(sr / 80)
    
    # We evaluate 4 tuners
    tuners = ["acf", "stft", "hybrid", "meta"]
    
    # We will log the pitch tracks and meta weights for visualization on the clean/noisy signals
    logged_tracks = {cond: {tuner: [] for tuner in tuners} for cond in conditions}
    logged_meta_raw = {cond: [] for cond in conditions} # Predicted weights before clipping
    logged_meta_weights = {cond: [] for cond in conditions}
    
    for cond_name, audio_signal in conditions.items():
        print(f"\nProcessing vocal condition: {cond_name.upper()}...")
        
        for tuner_name in tuners:
            print(f"  Running {tuner_name.upper()} tuner pitch correction...")
            
            # Setup overlap-add arrays
            output_audio = np.zeros(len(audio_signal) + win_size)
            window_sum = np.zeros_like(output_audio)
            
            # Setup running state
            prev_p_acf = 440.0
            prev_c_0_smooth = -13.6
            prev_stft_ratio = 0.25
            
            current_win = 4096 # Starting window size for adaptive routing
            
            num_blocks = (len(audio_signal) - win_size) // hop_size + 1
            
            for n in range(num_blocks):
                start = n * hop_size
                end = start + win_size
                block = audio_signal[start:end]
                
                # 1. Pitch detection on the center 4096 samples of the block
                center_frame = block[2048:6144] * np.hanning(4096)
                
                acf = compute_acf(center_frame)
                cep = compute_cepstrum(center_frame)
                stft_mag = compute_stft(center_frame, sr)
                
                # Raw Estimates
                p_acf, _ = estimate_pitch_acf(acf, sr)
                p_cep, _ = estimate_pitch_cepstrum(cep, sr)
                p_stft, _ = estimate_pitch_stft(stft_mag, sr)
                
                # Calibrated Confidences
                c_0 = cep[0]
                c_cep = np.clip((c_0 - (-10.0)) / (-13.6 - (-10.0)), 0.0, 1.0)
                
                peak_acf = np.max(acf[min_lag:max_lag])
                ratio_acf = peak_acf / acf[0]
                c_acf = np.clip((ratio_acf - 0.1) / (0.8 - 0.1), 0.0, 1.0)
                
                avg_spec = np.mean(stft_mag, axis=1)
                spec_range = avg_spec[min_bin:max_bin]
                ratio_stft = np.max(spec_range) / np.sum(spec_range)
                c_stft = np.clip((ratio_stft - 0.03) / (0.25 - 0.03), 0.0, 1.0)
                
                # Select detected pitch based on tuner baseline
                if tuner_name == "acf":
                    detected_pitch = p_acf
                elif tuner_name == "stft":
                    detected_pitch = p_stft
                elif tuner_name == "hybrid":
                    # Reactive hybrid fusion (ACF + Cepstrum)
                    detected_pitch = hybrid_pitch_estimate([p_acf, p_cep], [c_acf, c_cep])
                elif tuner_name == "meta":
                    # Meta-Representation Layer Fusion (ACF + Cepstrum + STFT)
                    x_feat, _, _, _, _, _, _, c_0_smooth, ratio_stft_smooth = extract_frame_features(
                        acf, cep, stft_mag, sr, prev_p_acf, prev_c_0_smooth, prev_stft_ratio, freqs, min_bin, max_bin, min_lag, max_lag
                    )
                    prev_p_acf = p_acf
                    prev_c_0_smooth = c_0_smooth
                    prev_stft_ratio = ratio_stft_smooth
                    
                    y_pred = x_feat @ W
                    y_pred_clipped = np.maximum(0.0, y_pred)
                    w_sum = np.sum(y_pred_clipped)
                    w_pred = y_pred_clipped / w_sum if w_sum > 0 else np.array([0.33, 0.33, 0.33])
                    
                    detected_pitch = hybrid_pitch_estimate([p_acf, p_cep, p_stft], w_pred)
                    
                    logged_meta_raw[cond_name].append(y_pred)
                    logged_meta_weights[cond_name].append(w_pred)
                
                logged_tracks[cond_name][tuner_name].append(detected_pitch)
                
                # 2. Pitch correction mapping to nearest target note (Scale A major: A, B, C#, D, E, F#, G#)
                # A chromatic scale target is cleaner and simpler for a general prototype:
                # Target Note: nearest MIDI note
                s = 0.0
                if 80.0 <= detected_pitch <= 1000.0:
                    midi = int(np.round(12 * np.log2(detected_pitch / 440.0) + 69))
                    # Check target note frequency
                    f_target = 440.0 * (2.0 ** ((midi - 69) / 12.0))
                    # Semitone shift steps
                    s = 12.0 * np.log2(f_target / detected_pitch)
                    # Safe clip to avoid extreme stretching distortion
                    s = np.clip(s, -4.0, 4.0)
                    
                # 3. Apply phase-vocoder pitch shift to the block
                shifted_block = librosa.effects.pitch_shift(block, sr=sr, n_steps=s)
                
                # 4. Overlap-add with Hanning window
                win = np.hanning(win_size)
                output_audio[start:end] += shifted_block * win
                window_sum[start:end] += win
                
            # Normalize overlap-add
            mask_norm = window_sum > 1e-5
            output_audio[mask_norm] /= window_sum[mask_norm]
            
            # Truncate and normalize peak to 0.95
            output_audio = output_audio[:len(audio_signal)]
            if np.max(np.abs(output_audio)) > 0:
                output_audio /= np.max(np.abs(output_audio))
                output_audio *= 0.95
                
            # Save the tuner output audio
            out_path = os.path.join(project_root, "results", "audio", f"{cond_name}_{tuner_name}.wav")
            save_wav(out_path, output_audio, sr)
            
    # Convert logged tracks to arrays
    # Frame center timestamps
    t_frames = np.array([(n * hop_size + 4096) / sr for n in range(len(logged_tracks["clean"]["acf"]))])
    
    # -----------------------------------------------------------------
    # Step 5: Plotting the "Internal Brain" Exposer Panel
    # -----------------------------------------------------------------
    print("\nGenerating visual report and plot...")
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    plt.subplots_adjust(hspace=0.35)
    
    # Panel 1: Pitch Correction Tracks under Noise
    ax1 = axes[0]
    # True vocal pitch (reference portamento + vibrato)
    t_ref = np.linspace(0, duration, len(clean_sig))
    ax1.plot(t_ref, f_profile, color="#666666", linestyle="--", alpha=0.5, label="Source Pitch (Vibrato)")
    
    # Plot ACF vs STFT vs Meta pitch estimates under noise
    ax1.plot(t_frames, logged_tracks["noisy"]["stft"], color="#a6d854", alpha=0.8, label="STFT Tuner Track")
    ax1.plot(t_frames, logged_tracks["noisy"]["acf"], color="#377eb8", alpha=0.8, label="ACF Tuner Track")
    ax1.plot(t_frames, logged_tracks["noisy"]["meta"], color="#33a02c", linewidth=2.5, label="Meta-Representation Tuner Track")
    ax1.set_title("Pitch Detector Tracks under Noisy Vocal Condition (σ = 0.15)", fontsize=13, fontweight='bold')
    ax1.set_ylabel("Detected Pitch (Hz)")
    ax1.set_ylim(150, 550)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)
    
    # Panel 2: The "Internal Brain" - Exposing the Representation Weights
    ax2 = axes[1]
    w_log = np.array(logged_meta_weights["noisy"])
    ax2.stackplot(t_frames, w_log[:, 0], w_log[:, 1], w_log[:, 2], 
                  labels=["ACF Weight", "Cepstrum Weight", "STFT Weight"], 
                  colors=["#377eb8", "#e7298a", "#a6d854"], alpha=0.75)
    ax2.set_title("The Internal Brain: Dynamic Representation Weights Exposer (Noisy Vocal)", fontsize=13, fontweight='bold')
    ax2.set_ylabel("Weight Fraction")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="lower left", fontsize=9)
    
    # Panel 3: Pitch Correction Error Comparison
    ax3 = axes[2]
    # Target midi note pitches over time
    midi_target_p = np.array([440.0 * (2.0 ** ((int(np.round(12 * np.log2(f / 440.0) + 69)) - 69) / 12.0)) for f in f_profile])
    # Downsample targets to frames
    target_p_frames = np.array([midi_target_p[int(n * hop_size + 4096)] for n in range(len(logged_tracks["noisy"]["acf"]))])
    
    acf_err = np.abs(np.array(logged_tracks["noisy"]["acf"]) - target_p_frames)
    stft_err = np.abs(np.array(logged_tracks["noisy"]["stft"]) - target_p_frames)
    meta_err = np.abs(np.array(logged_tracks["noisy"]["meta"]) - target_p_frames)
    
    ax3.plot(t_frames, acf_err, color="#377eb8", alpha=0.7, label="ACF Tuner Error")
    ax3.plot(t_frames, stft_err, color="#a6d854", alpha=0.7, label="STFT Tuner Error")
    ax3.plot(t_frames, meta_err, color="#33a02c", linewidth=2.5, label="Meta-Representation Tuner Error")
    ax3.set_title("Pitch Tuning Deviation (Error to Target Notes) under Noise", fontsize=13, fontweight='bold')
    ax3.set_ylabel("Deviation (Hz)")
    ax3.set_xlabel("Time (seconds)")
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend(loc="upper left", fontsize=9)
    
    # Save Plot
    output_path = os.path.join(project_root, "results", "exp019_adaptive_tuner.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print("-" * 60)
    print("PROTOTYPE V1 RUN SUCCESSFUL!")
    print("-" * 60)
    print(f"Generated WAV audio outputs saved to: results/audio/")
    print(f"Generated Exposer brain visualization saved to: {output_path}")
    print("-" * 60)
    
    # Print tuner performance summary
    print("Mean Tuning Deviation to Target Notes (Noisy Vocal):")
    print(f"  ACF-only Tuner  : {np.mean(acf_err):.2f} Hz")
    print(f"  STFT-only Tuner : {np.mean(stft_err):.2f} Hz")
    print(f"  Adaptive Tuner  : {np.mean(meta_err):.2f} Hz")
    print("-" * 60)
    print("Mean Deviation by Condition (Hz):")
    for cond in conditions:
        errs = {name: np.mean(np.abs(np.array(logged_tracks[cond][name]) - target_p_frames)) for name in tuners}
        print(f"  {cond:<10} ACF: {errs['acf']:.2f} | STFT: {errs['stft']:.2f} | "
              f"Hybrid: {errs['hybrid']:.2f} | Adaptive: {errs['meta']:.2f}")
    print("Adaptive Tuner Weights by Condition (mean after clipping):")
    for cond in conditions:
        w_acf, w_cep, w_stft = np.mean(logged_meta_weights[cond], axis=0)
        stft_neg = 100 * np.mean(np.array(logged_meta_raw[cond])[:, 2] < 0)
        same = 100 * np.mean(np.array(logged_tracks[cond]["meta"]) == np.array(logged_tracks[cond]["acf"]))
        print(f"  {cond:<10} ACF: {w_acf:.3f} | Cepstrum: {w_cep:.3f} | STFT: {w_stft:.3f} | "
              f"STFT predicted negative: {stft_neg:.0f}% of frames | same pitch as ACF: {same:.0f}% of frames")
    print("-" * 60)

if __name__ == "__main__":
    run_adaptive_tuner_prototype()
