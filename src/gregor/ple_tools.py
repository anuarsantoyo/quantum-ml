import numpy as np
import matplotlib.pyplot as plt
from numpy import exp, pi, sqrt, log
import lmfit
from scipy.constants import speed_of_light
from os import listdir, path

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

def plot_matrix(datamat, max_int=None):
    # 2D Plot from data
    if max_int:
        plt.matshow(datamat, vmax=max_int, cmap='inferno')
    else:
        plt.matshow(datamat, cmap='inferno')
    plt.colorbar()
    plt.show()

def read_params(filename_precursor, verbose=True):
    counts_file_trace = filename_precursor + '_volt_data_raw_trace.dat'
    with open(counts_file_trace) as f:
        header = [next(f) for x in range(11)]
    p_dict = {}
    p_dict['v_start'] = float(header[6].split(':')[1]) # start voltage, V
    p_dict['v_stop'] = float(header[7].split(':')[1]) # stop voltage, V
    p_dict['v_speed'] = float(header[8].split(':')[1]) # scan velocity, V/s
    p_dict['v_delta'] = abs(p_dict['v_stop'] - p_dict['v_start'])
    if verbose:
        print('Start voltage: {:.3f} V'.format(p_dict['v_start']))
        print('Stop voltage: {:.3f} V'.format(p_dict['v_stop']))
        print('Scan range: {:.3f} V'.format(p_dict['v_delta']))
        print('Scan speed: {:.3f} V/s'.format(p_dict['v_speed']))
    return p_dict

def identify_wl_outliers(wl, p):
    m = np.median(wl, axis=0)
    d_before_after = np.abs(m[0] - m[1])
    d = np.abs(wl - m)
    is_outlier = (d > d_before_after*p).any(axis=1)
    return is_outlier

def plot_wl_readings(wl, out=None):
    i = np.arange(len(wl))
    good = np.column_stack((i, wl))
    outliers = good[out]
    fig, ax = plt.subplots()
    ax.plot(good[:,0], good[:,1], 'r.', label='before')
    ax.plot(good[:,0], good[:,2], 'b.', label='after')
    if out is not None:
        ax.plot(outliers[:,0], outliers[:,1], 'ms', label='before rej.')
        ax.plot(outliers[:,0], outliers[:,2], 'cs', label='after rej.')
    ax.legend()
    ax.set_xlabel('Trace Index')
    ax.set_ylabel('Recorded Wavelength (nm)')
    plt.show()

def print_v(v, msg):
    if v:
        print(msg)

def read_wl_file(filename_precursor, which='trace', verbose=True, wl_outlier_p=0, return_abs_range=False):
    if which not in 'trace retrace':
        print('The which kw should be either trace or retrace.')
        return np.nan
    wl_file = '{}_wl_data_{}.dat'.format(filename_precursor, which)
    try:
        wl = np.genfromtxt(wl_file)
    except OSError as e:
        print_v(verbose, 'No wavemeter file found.')
        return np.nan
    #wl_successful = wl[(wl > 0).all(axis=1)]
    
    # replace under/overexposed values with nan
    # replace zeros with nan
    wl[(wl <= 0).any(axis=1)] = np.nan
    unsuccesful = np.count_nonzero(np.isnan(wl).any(axis=1))
    ratio = (len(wl) - unsuccesful) / len(wl)
    print_v(verbose, 'Wavemeter success rate ({}):   {:.2%}'.format(which, ratio))
    if ratio == 0:
        print_v(verbose, 'Wavemeter file contain no meaningful values.')
        return np.nan
    
    if wl_outlier_p != 0:
        outliers = identify_wl_outliers(wl, wl_outlier_p)
        n = np.count_nonzero(outliers)
        if n != 0:
            ratio = n / len(wl)
            print_v(verbose, 'Discarding {:.1%} of wavelength readings as outliers.'.format(ratio))
            plot_wl_readings(wl, outliers)
            wl[outliers] = np.nan
    
    # non-permanent awfully hacked solution
    if return_abs_range:
        freq = speed_of_light / wl
        
        mean_start_freq = freq[:, 0].mean()
        mean_stop_freq = freq[:, 1].mean()
        return mean_start_freq, mean_stop_freq
    
    freq_range = speed_of_light * np.abs(1/wl[:,0] - 1/wl[:,1])
    
    return freq_range

def gen_datamat(filename):
    datamat = np.loadtxt(filename)
    # make sure datamat is 2d
    if datamat.ndim == 1:
        datamat = datamat.reshape(1, datamat.size)
    return datamat

def read_data_files(filename_precursor, freq_range=np.nan, verbose=True, use_wl_file=True,
                    which='both', wl_outlier_p=0, abs_freq=False):
    params = read_params(filename_precursor, verbose=verbose)
    counts_file_trace = filename_precursor + '_volt_data_raw_trace.dat'
    counts_file_retrace = filename_precursor + '_volt_data_raw_retrace.dat'
    
    if which == 'trace':
        datamat = gen_datamat(counts_file_trace)
    elif which == 'retrace':
        datamat = gen_datamat(counts_file_retrace)
        datamat = np.fliplr(datamat)
    elif which == 'both':
        datamat_trace = gen_datamat(counts_file_trace)
        datamat_retrace = gen_datamat(counts_file_retrace)
        datamat_retrace = np.fliplr(datamat_retrace)
        
        # combine trace and retrace data into one matrix
        trace_count, step_count = datamat_trace.shape
        retrace_count, _ = datamat_retrace.shape
        if retrace_count < trace_count:
            datamat_trace = datamat_trace[:-1]
            trace_count -=1
            if verbose:
                print('One more trace than retraces. Discarding that trace.')
        
        datamat = np.empty([2*trace_count, step_count])
        datamat[0::2] = datamat_trace
        datamat[1::2] = datamat_retrace
    else:
        print('Unknown which kwarg. Use either trace, retrace or both.')
        return np.empty(0), np.empty(0)
    
    scan_count, step_count = datamat.shape
    if verbose:
        print('Total number of scans:', scan_count)
        print('Steps per scan:', step_count)
        print('Maximum count rate:', datamat.max())
    
    freq_range_default = freq_range
    freq_range = np.nan
    
    if not use_wl_file and np.isnan(freq_range_default).all():
        print('No frequency range supplied. Cannot generate x-axis.')
    
    elif use_wl_file and which == 'both':
        freq_range_trace = read_wl_file(filename_precursor, which='trace', wl_outlier_p=wl_outlier_p)
        freq_range_retrace = read_wl_file(filename_precursor, which='retrace', wl_outlier_p=wl_outlier_p)
        if not np.isnan(freq_range_trace).all() and not np.isnan(freq_range_retrace).all():
            freq_range_both = np.concatenate((freq_range_trace, freq_range_retrace))
            freq_range = np.nanmean(freq_range_both)
            if verbose:
                print('Mean frequency range (trace):     {:.2f} +/- {:.2f} GHz'.format(np.nanmean(freq_range_trace), np.nanstd(freq_range_trace)))
                print('Mean frequency range (retrace):   {:.2f} +/- {:.2f} GHz'.format(np.nanmean(freq_range_retrace), np.nanstd(freq_range_retrace)))
                print('Mean frequency range (combined):  {:.2f} +/- {:.2f} GHz'.format(freq_range, np.nanstd(freq_range_both)))
        else:
            freq_range = np.nan
            
    elif use_wl_file:
        freq_range_a = read_wl_file(filename_precursor, which=which, wl_outlier_p=wl_outlier_p)
        if not np.isnan(freq_range_a).all():
            freq_range = np.nanmean(freq_range_a)
            std = np.nanstd(freq_range_a)
            if verbose:
                print('Mean frequency range ({}):     {:.2f} +/- {:.2f} GHz'.format(which, freq_range, std))
        else:
            freq_range = np.nan
            
    if np.isnan(freq_range).all():
        if np.isnan(freq_range_default).all():
            print('Wavemeter files contain no meaningful values. Cannot generate x-axis.')
        else:
            print('Wavemeter files contain no meaningful values. Fallback to supplied default.')
            freq_range = freq_range_default
    
    # create x-axis array: piezo voltage
    xVolt = np.linspace(params['v_start'], params['v_stop'], step_count)
    # conversion to laser frequency offset in GHz
    if not np.isnan(freq_range) and not abs_freq:
        xFreq = xVolt * freq_range / params['v_delta']
    elif not np.isnan(freq_range) and abs_freq:
        if which == 'both':
            which = 'trace'
        freq_start, freq_stop = read_wl_file(filename_precursor, which=which, wl_outlier_p=wl_outlier_p, return_abs_range=True)
        xFreq = np.linspace(freq_start, freq_stop, step_count)
    else:
        xFreq = np.empty(0)
        
    return xFreq, datamat

def rebin_data(x, datamat, bin_width=2, verbose=True):
    bin_width = int(bin_width)
    scan_count = datamat.shape[0]
    bin_count_old = datamat.shape[1]
    if verbose:
        print('Bin count before rebinning:\t', bin_count_old)
        
    # trim some bins such that bin_count_old can be divided by bin_width
    remainder = int(bin_count_old % bin_width)
#     print('remainder', remainder)
    if remainder != 0:
        datamat = datamat[:,:-remainder]
        x = x[:-remainder]
        if verbose:
            print('Trimmed bins:\t', remainder)
    
    # do the actual rebinning: since datamat contains rates, taking the mean is appropriate
    
    datamat = datamat.reshape(scan_count, int(bin_count_old//bin_width), bin_width).mean(axis=2)
    x = x.reshape(-1, bin_width).mean(axis=1)  # or better x = x[::bin_width] ???
    if verbose: print('Bin count after rebinning:\t', datamat.shape[1])
    return x, datamat

def collect_precursors(dir_name, tag=None):
    if tag is None:
        data_precursors = [dir_name + '/' + i.split('_')[0] for i in listdir(dir_name) if i.endswith('data.dat')]
    else:
        ending = tag + '_volt_data.dat'
        data_precursors = [dir_name + '/' + i.split(tag)[0] + tag for i in listdir(dir_name) if i.endswith(ending)]
    return data_precursors

def collect_all_from_dir(dir_name, tag=None, replace_missing_x=False,
                         bin_width=np.nan, bin_res=np.nan, verbose=True, **kwargs):
    data_precursors = collect_precursors(dir_name, tag=tag)
    if not data_precursors:
        print('No file with tag {} found.'.format(tag))
        return [], []
    datamat_list = []
    x_axis_list = []
    for precursor in data_precursors:
        print()
        print(precursor)
        try:
            x_axis_freq, datamat = read_data_files(precursor, **kwargs)
        except OSError as e:
            print(e)
            continue
        x_axis_list.append(x_axis_freq)
        datamat_list.append(datamat)
    
    # replace missing x-axis with previous existing
    if replace_missing_x:
        for i, x_axis in enumerate(x_axis_list):
            if x_axis.size == 0:
                try:
                    next_not_empty = next(k for k in x_axis_list[i+1:] if k.size != 0)
                except StopIteration:
                    next_not_empty = x_axis_list[i-1]
                # replace
                x_axis_list[i] = next_not_empty
                print('Replaced x-axis of datamat {}.'.format(i))
                
    # binning
    print('\nBinning:')
    x_axis_list_binned, datamat_list_binned = [], []
    for x_axis, datamat in zip(x_axis_list, datamat_list):
        step_count = x_axis.size
        res_orig = 1e3 * np.diff(x_axis).mean()
        print('Original Resolution: {:.1f} MHz/step'.format(res_orig))

        if not np.isnan(bin_res):
            bin_width = round(bin_res / res_orig)
        if not np.isnan(bin_width):
            x_axis, datamat = rebin_data(x_axis, datamat, bin_width, verbose)
            res_after = 1e3 * np.diff(x_axis).mean()
            print('Resolution after rebinning:  {:.1f} MHz/step'.format(res_after))
            
        x_axis_list_binned.append(x_axis)
        datamat_list_binned.append(datamat)
    return x_axis_list_binned, datamat_list_binned

def collect_all_as_dict(dir_name, tag_element=None, **kwargs):
    tags = all_tags(dir_name)
    if tag_element is not None:
        tags = [t for t in tags if tag_element in t]
    data_dict = {}
    for tag in tags:
        data_dict[tag] = collect_all_from_dir(dir_name, tag=tag, **kwargs)
    return data_dict

def intensity_filter(_datamat, crit_lvl_index, verbose=True, placeholder=False):
    # find unique intensity levels inside the datamat array
    unique_intensities = np.unique(_datamat)
    # pick a critical level
    try:
        crit_lvl = unique_intensities[crit_lvl_index]
    except IndexError:
        crit_lvl = np.inf
    # select lines that contain at least one value above the critical level
    above_crit = (_datamat >= crit_lvl).any(axis=1)
    below_crit = np.invert(above_crit)
    n = np.count_nonzero(above_crit)
    
    if placeholder:
        datamat_crit = _datamat
        datamat_crit[below_crit] = np.nan
    else:
        #indices = np.arange(datamat.shape[0])
        #datamat_crit_indices = indices[below_crit]
        datamat_crit = _datamat[above_crit]
        
    if verbose:
        print('Number of unique values in data set:', len(unique_intensities))
        print('Criterion value for data selection:', crit_lvl)
        print('Number of Lines that contain at least one value above the critical level:', n)
    return datamat_crit

# fitting
gmodel = lmfit.models.GaussianModel() + lmfit.models.ConstantModel()
lmodel = lmfit.models.LorentzianModel() + lmfit.models.ConstantModel()
pvmodel = lmfit.models.PseudoVoigtModel() + lmfit.models.ConstantModel()
vmodel = lmfit.models.VoigtModel() + lmfit.models.ConstantModel()

def gauss_sigma(fwhm):
    return fwhm / (2*np.sqrt(2*np.log(2)))
def lorentz_sigma(fwhm):
    return fwhm / 2
def voigt_sigma(fwhm):
    return fwhm / 3.6013 # approximate
def gauss_fwhm(sigma):
    return sigma * (2*np.sqrt(2*np.log(2)))
def lorentz_fwhm(sigma):
    return sigma * 2

def fit_all_lines(data, xFreq, model_name='Voigt', fwhm_guess=0.05, vary_gamma=True, weights=None):
    params = None
    if model_name == 'Gaussian':
        model = gmodel
        sigma_guess = gauss_sigma(fwhm_guess)
    elif model_name == 'Lorentzian':
        model = lmodel
        sigma_guess = lorentz_sigma(fwhm_guess)
    elif model_name == 'Pseudo Voigt':
        model = pvmodel
        sigma_guess = lorentz_sigma(fwhm_guess)
    elif model_name == 'Voigt':
        model = vmodel
        sigma_guess = voigt_sigma(fwhm_guess)
        if vary_gamma:
            params = model.make_params()
            params['gamma'].set(value=sigma_guess, vary=True, expr=None, min=0)
    else:
        print('Unknown fitting model.')
        return []
    
    if params is None:
        params = model.make_params()
    results = []
    for y_values in data:
        if np.isnan(y_values).all():
            results.append(None)
            continue
        x_max = xFreq[y_values.argmax()]
        fit_result = model.fit(y_values, x=xFreq, params=params, weights=weights, amplitude=8000, center=x_max, sigma=sigma_guess)
        #try:
        #    fit_result = model.fit(y_values, x=xFreq, params=params, weights=weights, amplitude=8000, center=x_max, sigma=sigma_guess)
        #except ValueError:
        #    fit_result = None
        results.append(fit_result)
    return results

def plot_line(fit_result, x_axis, show_err=False, show_center=False, show_frac=False,
              xlim=[-1,1], index=np.nan, data_fmt='.-', filename=None, abs_x_axis=True,
              density=500, return_data=False):
    model_id =  fit_result.model.name
    if 'gaussian' in model_id:
        model_name = 'Gaussian'
    elif 'lorentzian' in model_id:
        model_name = 'Lorentzian'
    elif 'pvoigt' in model_id:
        model_name = 'Pseudo Voigt'
    elif 'voigt' in model_id:
        model_name = 'Voigt'

    y_values = fit_result.data
    x_max = x_axis[y_values.argmax()]
    rel_x_axis = x_axis - x_max
    
    # evalutate fit more densely to cover sharp peak
    x_eval_r = np.array(xlim) + x_max
    x_eval = np.linspace(x_eval_r[0], x_eval_r[1], density)
    y_fit = fit_result.eval(x=x_eval)
    x_fit = x_eval - x_max

    fwhm = 1e3 * fit_result.params['fwhm'].value
    try:
        err = 1e3 * fit_result.params['fwhm'].stderr
    except TypeError:
        err = np.nan
    center = fit_result.params['center'].value
    try:
        fraction = fit_result.params['fraction'].value
    except KeyError:
        fraction = np.nan
    
    fig, ax = plt.subplots(constrained_layout=True)
    if not np.isnan(index):
        ax.plot([],[],'w', label='Index: {}'.format(index))
    ax.plot(rel_x_axis, 1e-3 * y_values, data_fmt, label='Data')
    #ax.plot(rel_x_axis, 1e-3 * fit_result.best_fit, 'r', label=model_name+' Fit')
    ax.plot(x_fit, 1e-3 * y_fit, 'r', label=model_name+' Fit')
    
    if show_err:
        ax.plot([],[],'w', label='w = {:.0f} +/- {:.0f} MHz'.format(fwhm, err))
    else:
        ax.plot([],[],'w', label='w = {:.0f} MHz'.format(fwhm))
    if show_frac:
        ax.plot([],[],'w', label='$\\alpha_L$ = {:.2f}'.format(fraction))
    if show_center:
        ax.plot([],[],'w', label='$f_c$ = {:.2f} GHz'.format(center))
    
    if abs_x_axis:
        secax = ax.secondary_xaxis('top', functions=(lambda x: x+x_max,
                                                     lambda x: x-x_max))
        secax.set_xlabel('Laser Detuning (GHz)')
    ax.set_xlabel('Relative Laser Detuning (GHz)')
    ax.set_xlim(xlim)
    ax.set_ylabel('APD Signal (kc/s)')
    ax.legend(loc='upper right')
    if filename:
        plt.savefig(filename)
    plt.show()
    if return_data:
        xy_data = np.stack((x_axis, y_values), axis=1)
        xy_fit = np.stack((x_eval, y_fit), axis=1)
        return xy_data, xy_fit
    else:
        return fig
    
def fwhm_filter(fit_results, fwhm_min, fwhm_max, placeholder=False):
    filtered_results = []
    for result in fit_results:
        if result is None:
            if placeholder:
                filtered_results.append(None)
            continue
        fwhm = result.params['fwhm'].value
        if (fwhm_min < fwhm and fwhm < fwhm_max):
            filtered_results.append(result)
        else:
            if placeholder:
                filtered_results.append(None)
    return filtered_results

def amplitude_filter(fit_results, p_min, placeholder=False):
    filtered_results = []
    for result in fit_results:
        if result is None:
            if placeholder:
                filtered_results.append(None)
            continue
        a = result.params['height'].value
        max_int = result.data.max()
        p = a / max_int
        if p > p_min:
            filtered_results.append(result)
        else:
            if placeholder:
                filtered_results.append(None)
    return filtered_results

def print_summary(results):
    results = [res for res in results if res is not None]
    print('Number of lines that meet both criteria:', len(results))
    fwhm = np.array([result.params['fwhm'].value for result in results])*1e3
    print('Fitted FWHM Mean: {:.1f} MHz'.format(fwhm.mean()))
    print('Fitted FWHM Std.: {:.1f} MHz'.format(fwhm.std()))
    
    try:
        gamma = np.array([result.params['gamma'].value for result in results])
    except:
        pass
    else:
        sigma = np.array([result.params['sigma'].value for result in results])
        fwhm_hom = lorentz_fwhm(gamma)*1e3
        fwhm_inhom = gauss_fwhm(sigma)*1e3
        print('Fitted hom. FWHM Mean: {:.1f} MHz'.format(fwhm_hom.mean()))
        print('Fitted hom. FWHM Std.: {:.1f} MHz'.format(fwhm_hom.std()))
        print('Fitted inhom. FWHM Mean: {:.1f} MHz'.format(fwhm_inhom.mean()))
        print('Fitted inhom. FWHM Std.: {:.1f} MHz'.format(fwhm_inhom.std()))
        
    try:
        fraction = np.array([result.params['fraction'].value for result in results])
    except:
        pass
    else:
        print('Fitted Lorentzian Contribution Mean: {:.2f}'.format(fraction.mean()))
        print('Fitted Lorentzian Contribution Std.: {:.2f}'.format(fraction.std()))

def find_max(x, data, xc, fwhm):
    x_min = xc - (fwhm / 2)
    x_max = xc + (fwhm / 2)
    x_within_peak = np.logical_and(x > x_min, x < x_max)
    try:
        return data[x_within_peak].max()
    except ValueError:
        # if data[x_within_peak] is empty
        return np.nan

# Gregor change int_filter_level 3 - > 2

def get_fit_results(data_dict, param_names=['fwhm'], int_filter_level = 2, amp_filter_p=0.0,
                    verbose=True, plot_lines=False, **kwargs):
    res_dict = {p: {} for p in param_names}
    for tag, (freq_axis_list, datamat_list) in data_dict.items():
        if verbose:
            print(tag)
        for p in param_names:
            res_dict[p][tag] = []
        for freq_axis, datamat in zip(freq_axis_list, datamat_list):
            if verbose:
                print('Total number of lines: ', datamat.shape[0])
                print('Maximum count rate: ', datamat.max())
            datamat_crit = intensity_filter(datamat, int_filter_level, verbose=verbose, placeholder=True)

            # is this the best way? return none type?
            try:
                fit_results = fit_all_lines(datamat_crit, freq_axis, **kwargs)
            except ValueError:
                print('Could not Fit.')
                #fail += 1
                continue
            
            fit_results = amplitude_filter(fit_results, amp_filter_p, placeholder=True)
            
            if plot_lines:
                for res in fit_results:
                    if res is None:
                        continue
                    plot_line(res, freq_axis)

            for param_name in param_names:
                value, stderr = [], []
                for result in fit_results:
                    if result is None:
                        value.append(np.nan)
                        stderr.append(np.nan)
                        continue
                    if param_name == 'max':
                        _value = find_max(freq_axis, result.data,
                                          result.params['center'].value,
                                          result.params['fwhm'].value)
                        err = np.nan
                    else:
                        param = result.params[param_name]
                        _value = param.value
                        err = param.stderr
                    value.append(_value)
                    if err:
                        stderr.append(err)
                    else:
                        stderr.append(np.nan)
                value = np.array(value)
                stderr = np.array(stderr)
                combined = np.zeros((value.size, 2))
                combined[:,0] = value
                combined[:,1] = stderr
                res_dict[param_name][tag].append(combined)
    return res_dict
        
def linewidth_histogram_multiple(_linewidth_dict, threshold=None, f_min=10, title='Linewidth Histogram', filename=None,
                                x_lbl='Optical Linewidth (MHz)'):
    linewidth_dict = _linewidth_dict.copy()
    if type(linewidth_dict) is not dict:
        linewidth_dict = {'': linewidth_dict}
    y_ecdf = {}
    linewidth_total = np.empty(0)
    for tag, data in linewidth_dict.items():
        if threshold:
            above_threshold = data > threshold
            count = np.count_nonzero(above_threshold)
            print('Discarding {0}\tlines from {1} with a width > {2} MHz.'.format(count, tag, threshold))
            data = data[np.invert(above_threshold)]
        linewidth_total = np.append(linewidth_total, data)
        linewidth_dict[tag] = np.sort(data)
        n = len(data)
        y = np.arange(1, n+1) / float(n)
        y_ecdf[tag] = y
    linewidth_total.sort()
    n = len(linewidth_total)
    y_ecdf_total = np.arange(1, n+1) / float(n)
    
    fig, axs = plt.subplots(2, 1, sharex=True)
    h_ax = axs[0]
    e_ax = axs[1]
    if threshold:
        bins = np.linspace(f_min, threshold, 30)
    else:
        bins = np.linspace(f_min, np.nanmax(linewidth_total), 30)
    h_ax.hist(linewidth_dict.values(), bins=bins, rwidth=0.85, stacked=True, label=list(linewidth_dict.keys()))
    for key in linewidth_dict.keys():
        e_ax.plot(linewidth_dict[key], y_ecdf[key], label=key)
    if len(linewidth_dict.values()) > 1:
        e_ax.plot(linewidth_total, y_ecdf_total, label='total')
    h_ax.set_ylabel('Count')
    e_ax.set_ylim([0,1])
    if not list(linewidth_dict.keys()) == ['']:
        h_ax.legend()
        e_ax.legend()
    e_ax.set_ylabel('ECDF')
    e_ax.set_xlabel(x_lbl)
    h_ax.set_title(title)
    if filename:
        plt.savefig(filename)

def fit_inh(x_axis, datamat, fwhm_range=(0.02, 5)):
    sum_of_lines = datamat.sum(axis=0)
    
    params = gmodel.make_params()
    params['amplitude'].set(value=(sum_of_lines.max()/2), min=0)
    s_min = gauss_sigma(fwhm_range[0])
    s_max = gauss_sigma(fwhm_range[1])
    s_val = gauss_sigma(fwhm_range[1] - fwhm_range[0])
    params['sigma'].set(value=s_val, min=s_min, max=s_max)
    params['center'].set(value=x_axis[sum_of_lines.argmax()])
    result = gmodel.fit(sum_of_lines, x=x_axis, params=params)
    
    return result

def plot_inh(x_axis, datamat, title='Inhomogeneous Linewidth', xlim=None, filename=None, cmap='Greys', **kwargs):
    result = fit_inh(x_axis, datamat, **kwargs)
    
    fig, (ax, ax2) = plt.subplots(2, sharex=True)
    ax.plot(x_axis, result.data, label='Data')
    ax.plot(x_axis, result.best_fit, label='Gaussian Fit')
    fwhm_ghz = result.params['fwhm'].value
    if fwhm_ghz < 1.0:
        label = '$w$ = {:.0f} MHz'.format(1e3*fwhm_ghz)
    else:
        label = '$w$ = {:.2f} GHz'.format(fwhm_ghz)
    ax.plot([], [], 'w', label=label)
    ax.ticklabel_format(scilimits=(-5, 3))
    ax.set_ylabel('Sum of Intensity')
    
    x_axis_binned, datamat_binned = rebin_data(x_axis, datamat, bin_width=15, verbose=False)
    line_count = datamat_binned.shape[0]
    line_index = np.arange(line_count)
    ax2.contourf(x_axis_binned, line_index, datamat_binned, cmap=cmap)
    ax2.set_ylabel('Line Index')
    
    ax2.set_xlabel('Laser Detuning (GHz)')
    ax.set_title(title)
    ax.autoscale(enable=True, axis='x', tight=True)
    
    if xlim is not None:
        ax2.set_xlim(xlim)
    
    ax.legend()
    if filename:
        plt.savefig(filename)
    plt.show()
    
def inv_variance_weighting(a):
    a = a[~np.isnan(a).any(axis=1)]
    data = a[:,0]
    weights = 1 / a[:,1]**2
    avg, sum_of_weights = np.average(data, weights=weights, returned=True)
    std = np.sqrt(1 / sum_of_weights)
    return avg, std

def collect_tags(dir_name):
    all_files = listdir(dir_name)
    all_files.sort()

    meas_dict = {}
    for f in all_files:
        if f.endswith('raw_retrace.dat'):
            i_start_tag = f.find('_')+1
            i_end_tag = f.find('_volt')
            date = f[:i_start_tag-1]
            tag = f[i_start_tag:i_end_tag]
            try:
                meas_dict[tag].append(date)
            except KeyError:
                meas_dict[tag] = []
    return meas_dict

def print_tags(dir_name):
    md = collect_tags(dir_name)
    for k in md.keys():
        print(k)

def all_tags(dir_name):
    return list(collect_tags(dir_name).keys())

def get_rates(center_list, jump_time, verbose=True):
    rates = np.empty((0, 2))
    tot, bright, cons = 0, 0, 0
    for center_array in center_list:
        center = center_array[:,0]
        err = center_array[:,1]

        tot += center.size
        bright += np.count_nonzero(~np.isnan(center))

        d = np.abs(center[1:] - center[:-1])
        cons += np.count_nonzero(~np.isnan(d))

        err_sq = err**2
        j_err = np.sqrt(err_sq[1:] + err_sq[:-1])

        combined = np.empty((d.size, 2))
        combined[:,0] = d / jump_time
        combined[:,1] = j_err / jump_time

        rates = np.append(rates, combined, axis=0)
        
    if verbose:
        print('Total number of lines:      {}'.format(tot))
        print('Lines fulfilling criteria:  {}'.format(bright))
        print('Of these, consecutive:      {} ({:.0%})'.format(cons, cons/bright))
    return rates[~np.isnan(rates[:,0])]