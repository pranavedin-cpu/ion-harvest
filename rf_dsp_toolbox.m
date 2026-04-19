function outputs = rf_dsp_toolbox(action, data, varargin)
    % ION HARVEST — MATLAB DSP Toolbox v1.0
    % Efficient and simple signal processing routines for RAKSHA-NETRA
    
    switch action
        case 'os_cfar'
            outputs = matlab_os_cfar(data, varargin{1});
        case 'extract_features'
            outputs = matlab_extract_features(data);
        otherwise
            error('Unknown DSP action');
    end
end

function hits = matlab_os_cfar(power_spectrum, threshold)
    % Ordered Statistic CFAR implementation
    % power_spectrum: 1xN array of power values
    % threshold: db above noise floor
    
    n = length(power_spectrum);
    window_size = 32;
    guard_cells = 4;
    k = floor(window_size * 0.75);
    
    hits = [];
    for i = (window_size + 1):(n - window_size)
        % Extract training windows
        left = power_spectrum(i-window_size : i-guard_cells-1);
        right = power_spectrum(i+guard_cells+1 : i+window_size);
        training = [left, right];
        
        % OS-CFAR estimate
        sorted_training = sort(training);
        noise_floor = sorted_training(k);
        
        if power_spectrum(i) > (noise_floor + threshold)
            hits = [hits, i];
        end
    end
end

function features = matlab_extract_features(iq_samples)
    % High-resolution feature extraction
    % iq_samples: Complex array from RTL-SDR
    
    % Ensure data is double
    iq = double(iq_samples);
    
    % Time Domain Features
    amplitude = abs(iq);
    phase = unwrap(angle(iq));
    freq = diff(phase);
    
    % Statistics
    amp_mean = mean(amplitude);
    amp_std = std(amplitude);
    amp_skew = mean(((amplitude - amp_mean) / amp_std).^3);
    
    % Frequency Domain Features (FFT)
    nfft = length(iq);
    psd = abs(fftshift(fft(iq))).^2;
    [peak_val, peak_idx] = max(psd);
    
    % Compile features into a vector for Python
    features = [amp_mean, amp_std, amp_skew, peak_val, double(peak_idx)];
end
