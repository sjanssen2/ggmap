import os
import re
import sys
import json
import shutil
import tarfile
from glob import glob

import numpy as np
import pandas as pd
import py7zr
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from IPython.display import Image, display

from ggmap import settings
from ggmap.execute import _executor
from ggmap.snippets import (pandas2biom, biom2pandas, sync_counts_metadata,
                            check_column_presents, collapseCounts_objects,
                            plotTaxonomy)


def QC(dir_fastqs:str,
       pattern_fwdfiles:str="*_R1_*.fastq.gz",
       r1r2_replace:(str, str)=("_R1_", "_R2_"),
       no_rev_seqs:bool=False, force_interactive=False, ignore_missing_R2=False,
       ppn:int=1, pmem:str='2GB', environment:str=settings.SPIKE_ENV,
       **executor_args):
    """Generates multiQC reports for all fastq files in a directory.

    Parameters
    ----------
    dir_fastqs : str
        Filepath to directory which contains one or more Sequencing fastq files.
    pattern_fwdfiles : str
        Unix pattern identify fastq files.
    r1r2_replace : (str, str)
        Source and Target infix to instruct how matching reverse fastQ files
        can be identified from forward fastQ files.
    no_rev_seqs : Boolean
        If True, no R2 (=reverse) reads are expected, i.e. processed
    force_interactive : Boolean
        Default False. Enforce creation of --interactive plots. Only useful if
        you keep the TMP directory via dirty=True, might lead to very large
        memory consumption of your browser.
    ignore_missing_R2 : Boolean
        Default is False.
        By default, this method checks if it find a R2 file for every R1 file.
        This is because R2 is infered from R1 filenames but sometimes they are
        just indicated by "1" and "2" instead of "_R1_" and "_R2_". Thus, the
        user need to define the r1r2_replace pattern, which might not fit to a
        specific set of sequence files. An Error is issued in this case.
        If you combine files from different runs, some might actually be SE and
        thus lack R2 altogether. Use `ignore_missing_R2`=True to surpress the
        error.
    """
    files_fwd = []
    files_rev = []
    for fp_fastq in sorted(glob(os.path.join(dir_fastqs, "**", pattern_fwdfiles), recursive=True)):
        if os.path.basename(fp_fastq).startswith('Undetermined_S0_'):
            continue

        files_fwd.append(os.path.abspath(fp_fastq))
        if (not no_rev_seqs):
            fp_rev = os.path.join(os.path.dirname(fp_fastq), os.path.basename(fp_fastq).replace(r1r2_replace[0], r1r2_replace[1]))
            if not os.path.exists(fp_rev):
                 if not ignore_missing_R2:
                     raise ValueError('Cannot find reverse file for forward file:\n  fwd: %s\n   rev: %s\nCheck r1r2_replace pattern!' % (fp_fastq, fp_rev))
            else:
                files_rev.append(os.path.abspath(fp_rev))
    if (len(files_fwd) + len(files_rev)) <= 0:
        raise ValueError("No fwd fastQ files in '%s' found. Check dir_fastqs and pattern_fwdfiles!" % dir_fastqs)
    if (not no_rev_seqs) & (len(files_fwd) != len(files_rev)):
        if ignore_missing_R2 is False:
            raise ValueError("Number of fwd (%i) and rev (%i) files no not match!" % (len(files_fwd), len(files_rev)))

    def pre_execute(workdir, args):
        with open("%s/commands.txt" % workdir, "w") as f:
            os.makedirs('%s/forward/' % workdir, exist_ok=True)
            for fp_fwd in files_fwd:
                f.write('fastqc --noextract --outdir %s --threads 1 %s\n' % (
                    '%s/forward/' % workdir, fp_fwd))
            if not args['no_rev_seqs']:
                os.makedirs('%s/reverse/' % workdir, exist_ok=True)
                for fp_rev in files_rev:
                    f.write('fastqc --noextract --outdir %s --threads 1 %s\n' % (
                        '%s/reverse/' % workdir, fp_rev))

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        commands['main'] = [
            'var_fastqcCMD=`head -n ${%s} %s/commands.txt | tail -n 1 | cut -f 1`' % (
                settings.VARNAME_PBSARRAY, workdir),
            '$var_fastqcCMD'
             ]

        directions = ['forward']
        if not args['no_rev_seqs']:
            directions.append('reverse')
        for direction in directions:
            fp_outdir = '%s/%s/multiqc_data/' % (workdir, direction)
            fp_report = '%s/%s/multiqc_report.html' % (workdir, direction)
            param_interactive = ''
            if force_interactive:
                param_interactive = ' --interactive '
            commands['post'].append('multiqc %s --filename %s --outdir %s --flat %s/%s' % (
                param_interactive, fp_report, fp_outdir, workdir, direction
            ))

        return commands

    def post_execute(workdir, args):
        dry = executor_args['dry'] if 'dry' in executor_args else True

        directions = ['forward']
        if not args['no_rev_seqs']:
            directions.append('reverse')

        results = dict()
        fps_reports = glob('%s/**/multiqc_report.html' % workdir, recursive=True)
        if len(fps_reports) < 1:
            raise ValueError("Cannot find any multiqc HTML report. Something must be broken. Please inspect your log files and/or re-execute.")
        for fp_report in fps_reports:
            direction = os.path.dirname(fp_report).split('/')[-1]
            with open(fp_report, 'r') as f:
                # save full html report here ...
                results['multiqc_%s' % direction] = ''.join(f.readlines())

        return results

    def post_cache(cache_results):
        for direction in ['forward', 'reverse']:
            if 'multiqc_%s' % direction in cache_results['results'].keys():
                # ... and parse after cache for better debugging should HTML tags change with multiQC version changes.
                for line in cache_results['results']['multiqc_%s' % direction].split('\n'):
                    if 'id="mqc_fastqc_per_base_sequence_quality_plot' in line or \
                       'id="mqc_fastqc_per_base_sequence_quality_plot_1' in line or \
                       'id="fastqc_per_base_sequence_quality_plot' in line:
                        png_search = re.search('img src="(.*?)".*/></div>', line)
                        g = Image(url=png_search[1])
                        cache_results['results']['mean-quality-scores_%s' % direction] = g

        display(cache_results['results']['mean-quality-scores_forward'])
        if 'mean-quality-scores_reverse' in cache_results['results'].keys():
            display(cache_results['results']['mean-quality-scores_reverse'])
        return cache_results
    QC.post_cache = post_cache

    return _executor('qc',
                     {'dir_fastqs': os.path.abspath(dir_fastqs),
                      'pattern_fwdfiles': pattern_fwdfiles,
                      'r1r2_replace': r1r2_replace,
                      'no_rev_seqs': no_rev_seqs
                      },
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=environment,
                     ppn=ppn,
                     pmem=pmem,
                     array=(len(files_fwd) + len(files_rev)),
                     **executor_args)


def trimprimers(dir_fastqs:str,
       primerseq_fwd:str,
       primerseq_rev:str,
       dir_target:str=None,
       pattern_fwdfiles:str="*_R1_*.fastq.gz",
       r1r2_replace:(str, str)=("_R1_", "_R2_"),
       no_rev_seqs:bool=False,
       ppn:int=1, pmem:str='4GB', environment:str=settings.SPIKE_ENV,
       **executor_args):
    """Trimms all fastq files in a directory.

    Parameters
    ----------
    dir_fastqs : str
        Filepath to directory which contains one or more Sequencing fastq files.
    primerseq_fwd : str
        Forward primer nucleotide sequence.
    primerseq_rev : str
        Reverse primer nucleotide sequence.
    dir_target : str
        Filepath of target directory into which trimmed files shall be moved.
        Default: None, i.e. remove files with temporary directory.
    pattern_fwdfiles : str
        Unix pattern identify fastq files.
    r1r2_replace : (str, str)
        Source and Target infix to instruct how matching reverse fastQ files
        can be identified from forward fastQ files.
    no_rev_seqs : Boolean
        If True, no R2 (=reverse) reads are expected, i.e. processed
    """
    KNOWNPRIMER = {
        'GTGCCAGCMGCCGCGGTAA': {
            'gene': '16s',
            'region': 'V4',
            'orientation': 'fwd',
            'position': '515f',
            'reference': 'Caporaso et al.',
            'doi': '10.1073/pnas.1000080107'},
        'GGACTACHVGGGTWTCTAAT': {
            'gene': '16s',
            'region': 'V4',
            'orientation': 'rev',
            'position': '806r',
            'reference': 'Caporaso et al.',
            'doi': '10.1073/pnas.1000080107'},

        'GTGYCAGCMGCCGCGGTAA': {
            'gene': '16s',
            'region': 'V4',
            'orientation': 'rev',
            'position': '806r',
            'reference': 'Parada et al.',
            'doi': '10.1111/1462-2920.13023'},
        'GGACTACNVGGGTWTCTAAT': {
            'gene': '16s',
            'region': 'V4',
            'orientation': 'rev',
            'position': '806r',
            'reference': 'Apprill et al.',
            'doi': '10.3354/ame01753'},

        'CCTACGGGNGGCWGCAG': {
            'gene': '16s',
            'region': 'V34',
            'orientation': 'fwd',
            'position': '341f',
            'reference': 'Klindworth et al.',
            'doi': '10.1093/nar/gks808'},
        'GACTACHVGGGTATCTAATCC': {
            'gene': '16s',
            'region': 'V34',
            'orientation': 'rev',
            'position': '785r',
            'reference': 'Klindworth et al.',
            'doi': '10.1093/nar/gks808'},

        'GTGYCAGCMGCCGCGGTAA': {
            'gene': '16s',
            'region': 'V45',
            'orientation': 'fwd',
            'position': '515f',
            'reference': 'Parada et al. 2016',
            'doi': '10.1111/1462-2920.13023'},
        'CCGYCAATTYMTTTRAGTTT': {
            'gene': '16s',
            'region': 'V45',
            'orientation': 'rev',
            'position': '926r',
            'reference': 'Parada et al. 2016',
            'doi': '10.1111/1462-2920.13023'},

        "CCTAYGGGDBGCWGCAG": {
            'gene': '16s',
            'region': 'V34',
            'orientation': 'fwd',
            'position': '341f',
            'reference': 'Quick-16S Plus NGS Library Prep Kit (V3-V4, UDI)',
            'doi': 'https://www.zymoresearch.de/products/quick-16s-plus-ngs-library-prep-kit-v3-v4-udi'},
        "GACTACNVGGGTMTCTAATCC": {
            'gene': '16s',
            'region': 'V34',
            'orientation': 'rev',
            'position': '806r',
            'reference': 'Quick-16S Plus NGS Library Prep Kit (V3-V4, UDI)',
            'doi': 'https://www.zymoresearch.de/products/quick-16s-plus-ngs-library-prep-kit-v3-v4-udi'},
    }
    if primerseq_fwd.upper() not in KNOWNPRIMER.keys():
        print("Forward primer sequence unknown.")
    if primerseq_rev.upper() not in KNOWNPRIMER.keys():
        print("Reverse primer sequence unknown.")

    files_fwd = []
    files_rev = []
    for fp_fastq in sorted(glob(os.path.join(dir_fastqs, "**", pattern_fwdfiles), recursive=True)):
        if os.path.basename(fp_fastq).startswith('Undetermined_S0_'):
            continue

        files_fwd.append(os.path.abspath(fp_fastq))
        if not no_rev_seqs:
            fp_rev = os.path.join(os.path.dirname(fp_fastq), os.path.basename(fp_fastq).replace(r1r2_replace[0], r1r2_replace[1]))
            if not os.path.exists(fp_rev):
                raise ValueError('Cannot find reverse file for forward file:\n  fwd: %s\n   rev: %s\nCheck r1r2_replace pattern!' % (fp_fastq, fp_rev))
            files_rev.append(os.path.abspath(fp_rev))
    if (len(files_fwd) + len(files_rev)) <= 0:
        raise ValueError("No fwd fastQ files found in %s. Check dir_fastqs and pattern_fwdfiles!" % dir_fastqs)
    if (not no_rev_seqs) & (len(files_fwd) != len(files_rev)):
        raise ValueError("Number of fwd (%i) and rev (%i) files no not match!" % (len(files_fwd), len(files_rev)))

    def pre_execute(workdir, args):
        with open("%s/commands.txt" % workdir, "w") as f:
            if not args['no_rev_seqs']:
                for fp_fwd, fp_rev in zip(files_fwd, files_rev):
                    f.write('cutadapt --json %s/%s.report.json -g %s -G %s -n 2 -o %s/%s -p %s/%s -m 1 --max-n 0.999 %s %s\n' % (
                        workdir, os.path.basename(fp_fwd),
                        primerseq_fwd, primerseq_rev,
                        workdir, os.path.basename(fp_fwd), workdir, os.path.basename(fp_rev),
                        fp_fwd, fp_rev))
            else:
                for fp_fwd in files_fwd:
                    f.write('cutadapt --json %s/%s.report.json -g %s -n 1 -o %s/%s -m 1 --max-n 0.999 %s\n' % (
                        workdir, os.path.basename(fp_fwd),
                        primerseq_fwd,
                        workdir, os.path.basename(fp_fwd),
                        fp_fwd))

    def commands(workdir, ppn, args):
        commands = [
            'var_cutadaptCMD=`head -n ${%s} %s/commands.txt | tail -n 1 | cut -f 1`' % (
                settings.VARNAME_PBSARRAY, workdir),
            '$var_cutadaptCMD'
             ]
        return commands

    def post_execute(workdir, args):
        results = dict()

        res = []
        for fp_fwd in tqdm(files_fwd, 'collect trimming stats'):
            fp_report = os.path.join(workdir, os.path.basename(fp_fwd) + '.report.json')
            report = json.load(open(fp_report, 'r'))
            stats = report['basepair_counts']
            stats['sample_name'] = os.path.basename(report['input']['path1'])
            stats['is_paired'] = report['input']['paired']
            res.append(stats)
        results['report'] = pd.DataFrame(res)
        results['report'].columns = list(map(lambda x: x.replace('read1', 'forward').replace('read2', 'reverse'), results['report'].columns))

        if dir_target is not None:
            os.makedirs(dir_target, exist_ok=True)
            for fp_orig in files_fwd + files_rev:
                fp_src = os.path.join(workdir, os.path.basename(fp_orig))
                fp_target = os.path.join(dir_target, os.path.basename(fp_orig))
                if executor_args.get('verbose', sys.stderr) is not None:
                    print("moving trimmed file '%s' into '%s'" % (os.path.basename(fp_orig), dir_target), file=executor_args.get('verbose', sys.stderr))
                shutil.move(fp_src, fp_target)
        return results

    def post_cache(cache_results):
        summary = pd.DataFrame(index=['forward', 'reverse'], data=np.nan, columns=['read', 'written', 'ratio'])
        for direction in ['forward', 'reverse']:
            summary.loc[direction, 'read'] = cache_results['results']['report']['input_%s' % direction].mean()
            summary.loc[direction, 'written'] = cache_results['results']['report']['output_%s' % direction].mean()
            summary.loc[direction, 'ratio'] = (cache_results['results']['report']['output_%s' % direction] / cache_results['results']['report']['input_%s' % direction]).mean()
        summary = summary.dropna(axis=0, how='all')
        cache_results['results']['summary'] = summary

        if executor_args.get('verbose', sys.stderr) is not None:
            for l in cache_results['conda_list']:
                if l.startswith('cutadapt'):
                    print(l.strip())

        display(cache_results['results']['summary'])
        return cache_results

    return _executor('trim',
                     {'primerseq_fwd': primerseq_fwd,
                      'primerseq_rev': primerseq_rev,
                      'dir_fastqs': os.path.abspath(dir_fastqs),
                      'pattern_fwdfiles': pattern_fwdfiles,
                      'r1r2_replace': r1r2_replace,
                      'no_rev_seqs': no_rev_seqs
                      },
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=environment,
                     ppn=ppn,
                     pmem=pmem,
                     array=len(files_fwd),
                     **executor_args)


def _demux_decompression(fp, workdir, ppn, verbose=None):
    archive_type = None
    cmds = []
    env = None
    fp_outdir = None

    if fp.endswith('.tgz') or fp.endswith('.tar.gz'):
        archive_type = 'tgz'
        cmds = ['tar xzf %s -C %s/' % (fp, workdir)]
        ppn = 1
        # obtain root dir name in archive
        with tarfile.open(fp, "r:gz") as tar:
            first = tar.next()
            fp_outdir = os.path.join(workdir, first.name.split("/")[0])
    elif fp.endswith('.7z'):
        archive_type = '7zip'
        cmds = ['7z x %s -o%s/ -mmt=on' % (fp, workdir)]
        env = 'ggmap_spike'
        # obtain root dir name in archive
        with py7zr.SevenZipFile(fp, mode="r") as z:
            first = next(iter(z.list()))
            fp_outdir = os.path.join(workdir, first.filename.split("/")[0])
    else:
        raise NotImplementedError("Extraction not implemented for file type %s" % os.path.basename(fp))

    msg = "Found a compressed archive (%s)" % archive_type
    if os.path.exists(os.path.join(fp_outdir, 'RunInfo.xml')) and os.path.exists(os.path.join(fp_outdir, 'Data', 'Intensities', 'BaseCalls')):
        msg += ', which is already extracted in %s' % fp_outdir
        cmds = []
    else:
        msg += ', which will be automatically extract into %s' % fp_outdir
    if verbose:
        verbose.write(msg + '.\n')

    return {'cmds': cmds, 'ppn': ppn, 'environment': env, 'archive_type': archive_type, 'fp_data': os.path.join(workdir, fp_outdir)}


def demultiplex(fps_illuminadata: [str], fps_demuxsheet: [str], fp_output: str, use_bclconvert=True,
                bin_bclconvert = '/vol/jlab/bin/bcl-convert',
                ppn=10, pmem='16GB', ignore_warnings=False, environment=settings.SPIKE_ENV, **executor_args):
    """Demultiplexes (and de-compresses) multiple Illumina raw-data.

    Parameters
    ----------
    fps_illuminadata : [str]
        List of file-paths that either point to raw Illumina-directories OR to
        compressed archive files, containing these directories. Data will be
        de-compressed automatically.
    fps_demuxsheet : [str]
        List of file-paths to demultiplexing sheets. Ensure same order as
        in fp_illuminadata!!
    fp_output : str
        Output directory of all demultiplexing jobs.
    use_bclconvert : Bool or [Bool]
        Default: True or [True]
        When setting to False, older bcl2fastq will be used.
        If a list is provided, this value can be set for each demux job
    ignore_warnings : Bool
        Default: False
        Set to True, if you want to continue processing even if:
         - Illumina Demux-Sheets look wrong (no '[Header]', 'IEMFileVersion', 'Local Run Manager Analysis Id', 'FileFormatVersion' in first two lines)
         - Illumina data directory looks wrong ('RunInfo.xml', 'Data/Intensities/BaseCalls' missing)
         - Ignore too loose barcode mismatches
    bin_bclconvert : str
        Filepath to bclconvert binary.
    """
    # check number of fp_illuminadata and fp_demuxsheet match
    if isinstance(fps_illuminadata, str):
        raise ValueError("Provide fps_illuminadata as list, not single str!")
    if isinstance(fps_demuxsheet, str):
        raise ValueError("Provide fps_demuxsheet as list, not single str!")
    if len(fps_illuminadata) != len(fps_demuxsheet):
        raise ValueError('Numbers mismatch, you provide %i fps_illuminadata but %i fps_demuxsheet!' % (len(fps_illuminadata), len(fps_demuxsheet)))
    if isinstance(use_bclconvert, list):
        if len(fps_illuminadata) != len(use_bclconvert):
            raise ValueError('Number mismatch between %i demux jobs and %i flags for use_bclconvert!' % (len(fps_illuminadata), len(use_bclconvert)))
    else:
        # if only one global flag for use_bclconvert has been provided, make it a list of these flags
        use_bclconvert = [use_bclconvert] * len(fps_illuminadata)
    for i, (fp_data, fp_sheet, flag) in enumerate(zip(fps_illuminadata, fps_demuxsheet, use_bclconvert)):
        if not os.path.exists(fp_data):
            raise ValueError('File-path "%s" (%i-th element in fps_illuminadata) does not exist!' % (fp_data, (i+1)))
        if not os.path.exists(fp_sheet):
            raise ValueError('File-path "%s" (%i-th element in fps_demuxsheet) does not exist!' % (fp_sheet, (i+1)))

        # peek into demux sheet
        with open(fp_sheet, 'r') as f:
            firstlines = f.readlines()[:2]
            msg = ''
            if ('[Header]' not in firstlines[0]) or (('IEMFileVersion' not in firstlines[1]) and ('Local Run Manager Analysis Id' not in firstlines[1]) and ('FileFormatVersion' not in firstlines[1])):
                msg = "Your file '%s' does not look like a typical Illumina demultiplexing sheet. Please double check." % fp_sheet
                if ignore_warnings:
                    print(msg, file=sys.stderr)
                else:
                    msg += " If you are certain it is correct, switch parameter 'ignore_warnings' to True."
                    raise ValueError(msg)

        # In bcl2fastq the number of mismatch barcode nucleotides was set via cmd parameter.
        # In bcl-covert, this is set via according lines in the demux sheet, i.e. is under
        # control of the user. Therefore, this mechanism warns users IF values is too low.
        msg_warning = []
        with open(fp_sheet, 'r') as f:
            for line in f.readlines():
                if line.startswith('BarcodeMismatchesIndex'):
                    direction, value = line.split(',')[:2]
                    value = int(value)
                    if value <= 0:
                        msg_warning.append("In your demux sheet '%s', allowed barcode mismatch is probably too loose: %s=%i. I strongly recommend to increase to at least 1!" % (fp_sheet, direction, value))
        if len(msg_warning) > 0:
            if ignore_warnings:
                print('\n'.join(msg_warning), file=sys.stderr)
            else:
                msg = '\n'.join(msg_warning) + " Should you accept this setting, switch parameter 'ignore_warnings' to True."
                raise ValueError(msg)


        # peek into Illumina data directory
        if os.path.isfile(fp_data):
            # might be an archive, we here call the _add_decompression just to check if we know how to decompress, other results will be wrong
            res = _demux_decompression(fp_data, 'empty', 0, verbose=None)
        else:
            if not os.path.exists(os.path.join(fp_data, 'RunInfo.xml')) or not os.path.exists(os.path.join(fp_data, 'Data', 'Intensities', 'BaseCalls')):
                msg = "Your path '%s' does not look like a typical Illumina raw data directory. Please double check." % fp_data
                if ignore_warnings:
                    print(msg, file=sys.stderr)
                else:
                    msg += " If you are certain it is correct, switch parameter 'ignore_warnings' to True."
                    raise ValueError(msg)

    def pre_execute(workdir, args):
        os.makedirs(fp_output, exist_ok=True)
        if not os.access(fp_output, os.W_OK):
            raise ValueError("No write permission in %s directory!" % fp_output)

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        for i, (fp_data, fp_sheet, flag) in enumerate(zip(args['fps_illuminadata'], args['fps_demuxsheet'], args['use_bclconvert'])):
            commands['main'].append(
                ('if [ ${%s} -eq %i ]; then '
                 'echo "demultiplexing with sheet %s"; '
                 'fi') % (
                 settings.VARNAME_PBSARRAY, i+1,
                 fp_sheet)
                )

            fp_illumina_input = fp_data
            if os.path.isfile(fp_data):
                decomp = _demux_decompression(fp_data, workdir, ppn, executor_args.get('verbose', sys.stderr))
                commands['main'].append(
                    ('if [ ${%s} -eq %i ]; then '
                     '%s; '
                     'fi') % (
                     settings.VARNAME_PBSARRAY, i+1,
                     '\n'.join(decomp['cmds']))
                    )
                fp_illumina_input = decomp['fp_data']
            out_dir = os.path.abspath(os.path.join(fp_output, os.path.basename(fp_illumina_input)))

            cmd = ""
            if flag:
                cmd = '%s --force --output-directory %s --bcl-input-directory %s --sample-sheet %s --strict-mode false --bcl-sampleproject-subdirectories true --bcl-num-conversion-threads %i --bcl-num-compression-threads %i --bcl-num-decompression-threads %i --output-legacy-stats true' % (
                    bin_bclconvert,
                    out_dir,  # --output-directory
                    fp_illumina_input,  # --bcl-input-directory
                    fp_sheet,  # --sample-sheet
                    ppn,  # --bcl-num-conversion-threads
                    ppn,  # --bcl-num-compression-threads
                    ppn,  # --bcl-num-decompression-threads
                )
            else:
                cmd = "bcl2fastq --runfolder-dir %s --output-dir %s --ignore-missing-bcls --sample-sheet %s --loading-threads %i --processing-threads %i --writing-threads %i" % (
                    fp_illumina_input,
                    out_dir,
                    fp_sheet,
                    ppn, ppn, ppn)
            commands['main'].append(
                ('if [ ${%s} -eq %i ]; then '
                 '%s; '
                 'fi') % (
                 settings.VARNAME_PBSARRAY, i+1,
                 cmd)
                )

        return commands

    def post_execute(workdir, args):
        return fp_output

    return _executor('demux',
                     {'fps_illuminadata': list(map(os.path.abspath, fps_illuminadata)),
                      'fps_demuxsheet': list(map(os.path.abspath, fps_demuxsheet)),
                      'use_bclconvert': use_bclconvert},
                     pre_execute,
                     commands,
                     post_execute,
                     environment=environment,
                     ppn=ppn,
                     pmem=pmem,
                     array=len(fps_illuminadata),
                     **executor_args)



def dada2_pacbio(demux: pd.DataFrame, fp_fastqprefix: str=None, seq_primer_fwd: str="AGRGTTYGATYMTGGCTCAG", seq_primer_rwd: str="RGYTACCTTGTTACGACTT",
                 ppn=10, pmem='30GB', walltime='6:00:00', **executor_args):
    """Uses dada2 to demultiplex PacBio amplicon sequences and returns feature table.

    Paramaters
    ----------
    demux : Pandas.DataFrame
        Demultiplexing information. Must contain columns:
        - sample_name: should match to your metadata for this experiment.
        - fp_fastq: relative path to sequencing file in fastq format
    fp_fastqprefix : str
        Default: None
        If given, a directory pointing to the fastq files that prefixes all
        relative file paths given in the demux table, column "fp_fastq".
    seq_primer_fwd : str
        Default: "AGRGTTYGATYMTGGCTCAG" = F27
        The forward primer sequence.
    seq_primer_rwd : str
        Default: "RGYTACCTTGTTACGACTT" = R1492
        The reverse primer sequence.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose, dirty

    Returns
    -------
    Pandas.DataFrame: feature table.

    Install
    -------
    conda create --name dada2_pacbio -y
    conda activate dada2_pacbio

    # there is a concurrency issue with one of the used libaries, see https://github.com/benjjneb/dada2/issues/684
    # to solve, we need to make sure to use the following conda package
    conda install r-rcppparallel=4.4.3=r35h0357c0b_2 -c conda-forge -y

    # install dependencies devtools will complain about
    conda install -c r -c conda-forge r-git2r r-httr r-gh r-usethis

    ### somehow basic libraries cannot be found by default. Thus, I came up with a dirty hack:
    # the linker is ~/miniconda3/envs/dada2_pacbio/x86_64-conda_cos6-linux-gnu/bin/ld I renamed it into ld_bin and created a new bash script named ld
    # within the script I am adding paths to the linker. Content of this wrapper is:
    #	#!/usr/bin/bash
    #	ld -L/usr/lib64/ -L/home/jansses/miniconda3/envs/dada2_pacbio/x86_64-conda_cos6-linux-gnu/lib/ $@
    # don't forget to chmod a+x

    # you should not update to later version if R asks for, because this will crash condas R packages
    R
    	install.packages("devtools")
    	library("devtools")
    	devtools::install_github("benjjneb/dada2", ref="v1.12")
    	if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
    	BiocManager::install("gridExtra")
    	BiocManager::install("phyloseq")
    """
    MANDATORY_DEMUX_COLUMNS = ['sample_name', 'fp_fastqprefix']
    DEMUX_INTERNAL_COLUMNS = ['__demux_fp_fastq']

    def pre_execute(workdir, args):
        # test if demux table contains necessary columns
        missing_columns = []
        for c in MANDATORY_DEMUX_COLUMNS:
            if c not in args['demux'].columns:
                missing_columns.append(c)
        if len(missing_columns) > 0:
            raise ValueError("You demux table does not contain all mandatory columns. I am missing column(s) '%s'!" % "', '".join(missing_columns))

        # test that given demux column names do not collide with internally created columns
        colliding_columns = []

        for c in DEMUX_INTERNAL_COLUMNS:
            if c in args['demux'].columns:
                colliding_columns.append(c)
        if len(colliding_columns) > 0:
            raise ValueError("Your demux table contains columns whose names collide with internal operations. Please rename columns '%s'." % "', '".join(colliding_columns))

        # merge prefix and individual sample input file paths + test if files are present
        def _join_test_fps(fp_fastq):
            fp = os.path.join("" if fp_fastqprefix is None else fp_fastqprefix, fp_fastq)
            if os.path.exists(fp):
                return os.path.abspath(fp)
            else:
                return None
        args['demux']['__demux_fp_fastq'] = args['demux']['fp_fastqprefix'].apply(_join_test_fps)

        if args['demux']['__demux_fp_fastq'].dropna().shape[0] < args['demux'].shape[0]:
            raise ValueError("%i of %i fastq input files cannot be found! You might have to specify or correct the 'fp_fastqprefix'\n  %s" % (args['demux'][pd.isnull(args['demux']['__demux_fp_fastq'])].shape[0], args['demux'].shape[0], '  \n'.join(args['demux'][pd.isnull(args['demux']['__demux_fp_fastq'])]['fp_fastqprefix'].values)))

        duplicate_samples = args['demux'][args['demux']['sample_name'].isin(
            [n for n, c in args['demux']['sample_name'].value_counts().iteritems() if c > 1])]
        if duplicate_samples.shape[0] > 0:
            raise ValueError('Your demux table contains following duplicates:\n%s' % duplicate_samples['sample_name'].value_counts())

        # store demux table as input for R call
        args['demux'][['sample_name'] + DEMUX_INTERNAL_COLUMNS].to_csv("%s/demux.csv" % workdir, sep="\t")

        # generate R code
        with open('%s/dada2_pacbio.R' % workdir, 'w') as f:
            f.write('library(dada2); packageVersion("dada2")\n')
            f.write('library(Biostrings)\n')
            f.write('library(ShortRead)\n')
            f.write('library(ggplot2)\n')
            f.write('library(reshape2)\n')
            f.write('library(gridExtra)\n')
            f.write('library(phyloseq)\n')

            f.write('path.out <- "Figures/"\n')
            f.write('path.rds <- "RDS/"\n')
            f.write('F27 <- "%s"\n' % args['seq_primer_fwd'])
            f.write('R1492 <- "%s"\n' % args['seq_primer_rwd'])
            f.write('rc <- dada2:::rc\n')
            f.write('theme_set(theme_bw())\n')

            f.write('\n# list all input files: fastq\n')
            f.write('fns <- %s\n' % ('c(\n%s)' % ',\n'.join(map(lambda x: '    "%s"' % x, args['demux']['__demux_fp_fastq'].values))))

            f.write('\n# set tmp filename for primer less fastq\n')
            f.write('nops <- %s\n' % ('c(\n%s)' % ',\n'.join(map(lambda x: '    "%s"' % str(os.path.abspath(os.path.join(workdir, '01_noprimer', x+'.fastq'))), args['demux']['sample_name'].values))))
            f.write('\n# perform primer removal\n')
            f.write('prim <- removePrimers(fns, nops, primer.fwd=F27, primer.rev=dada2:::rc(R1492), orient=TRUE)\n')

            f.write('\n# inspect length distribution\n')
            f.write('lens.fn <- lapply(nops, function(fn) nchar(getSequences(fn)))\n')
            f.write('lens <- do.call(c, lens.fn)\n')
            f.write('write.table(lens, file="%s/results_lengthdistribution.csv", sep="\\t")\n' % workdir)

            f.write('\n# filter\n')
            f.write('filts <- %s\n' % ('c(\n%s)' % ',\n'.join(map(lambda x: '    "%s"' % str(os.path.abspath(os.path.join(workdir, '02_filtered', x+'.fastq'))), args['demux']['sample_name'].values))))
            f.write('track <- filterAndTrim(nops, filts, minQ=3, minLen=1000, maxLen=1600, maxN=0, rm.phix=FALSE, maxEE=2)\n')
            #f.write('write.table(track, file="%s/results_track.csv", sep="\\t")\n' % workdir)

            f.write('\n# dereplicate sequences\n')
            f.write('drp <- derepFastq(filts, verbose=TRUE)\n')

            f.write('\n# learn error model\n')
            f.write('errmodel <- learnErrors(drp, errorEstimationFunction=PacBioErrfun, BAND_SIZE=32, multithread=TRUE)\n')
            f.write('write.table(getErrors(errmodel), file="%s/results_errors_table.csv")\n' % workdir)
            f.write('saveRDS(errmodel, "%s/dada2_error_model.rds")\n' % workdir)

            f.write('\n# Denoise\n')
            f.write('dd2 <- dada(drp, err=errmodel, BAND_SIZE=32, multithread=TRUE)\n')
            f.write('saveRDS(dd2, "%s/dada2_error_model_dd2.rds")\n' % workdir)
            f.write('st2 <- makeSequenceTable(dd2)\n')
            f.write('write.table(st2, "%s/results_feature-table.csv", sep="\t")\n' % workdir)
            f.write('write.table(cbind(sample_name=c(%s), ccs=prim[,1], primers=prim[,2], filtered=track[,2], denoised=sapply(dd2, function(x) sum(x$denoised))), file="%s/results_summary.csv", sep="\\t")\n' % (','.join(map(lambda x: '"%s"' % x, args['demux']['sample_name'].values)), workdir))
            f.write('\n')

    def commands(workdir, ppn, args):
        commands = []

        commands.append('R --vanilla < %s/dada2_pacbio.R' % workdir)

        return commands

    def post_execute(workdir, args):
        counts = pd.read_csv('%s/results_feature-table.csv' % workdir, sep="\t").T.fillna(0).astype(int)
        counts.columns = map(lambda x: x[:-6] if x.endswith('.fastq') else x, counts.columns)
        lendistr = pd.read_csv('%s/results_lengthdistribution.csv' % workdir, sep="\t", squeeze=True)
        tracking = pd.read_csv('%s/results_summary.csv' % workdir, sep="\t", index_col=1).rename(columns={
            'ccs': '01_rawreads',
            'primers': '02_primers_removed',
            'filtered': '03_quality_filtering',
            'denoised': '04_final_counts',
        })
        del tracking['sample_name']
        tracking.index.name = 'sample_name'
        return {'counts': counts,
                'read_length_distribution': lendistr,
                'stats': tracking.sort_values('04_final_counts')}

    def post_cache(cache_results):
        # generate plot for read length distribution
        lendistr = cache_results['results']['read_length_distribution']
        fig, axes = plt.subplots(1, 1)
        g = sns.distplot(lendistr, kde=False, bins=100, ax=axes)
        g.set_xlim(lendistr.mean() - (2*lendistr.std()), lendistr.mean() + (2*lendistr.std()))
        g.set_ylabel('frequency')
        g.set_xlabel('read length')
        g.set_title('Histogram of read lengths\nWe expect to see a strong peak around ~1450bp')
        cache_results['results']['read_length_distribution'] = fig

        return cache_results

    return _executor('dada2_pacbio',
                     {'demux': demux.copy(),
                      'seq_primer_fwd': seq_primer_fwd,
                      'seq_primer_rwd': seq_primer_rwd},
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache=post_cache,
                     ppn=ppn,
                     pmem=pmem,
                     walltime=walltime,
                     environment=settings.DADA2PACBIO_ENV,
                     **executor_args)



def decontam(counts_raw: pd.DataFrame, sample_metadata: pd.DataFrame, taxonomy: pd.Series,
             col_concentration: str, col_sampletype: str="sample_type", name_control_sample: str="blank",
             cols_batch: [str]=[],
             threshold: float=0.5,
             rank: str='Genus',
             ppn=1, pmem='4GB', environment=settings.QIIME2_ENV, **executor_args):
    """Run decontam to remove kitome contamination in low biomass samples. See https://doi.org/10.1186/s40168-018-0605-2
    Also see: https://jordenrabasco.github.io/Q2_Decontam_Tutorial.html
    - does not handle cross contamination / spill over
    - best use with DNA concentrations AND blanks (= negative control samples)
    - "five to six negative control samples are sufficient to identify most contamination" quote from above paper
    - consider batch effects, i.e. diff runs / diff plates
    - apply per sample type: "we recommend applying decontam independently to samples collected from different environments" quote from above paper

    Parameters
    ----------
    counts_raw : pd.DataFrame
        Raw reads! i.e. prior to rarefaction, normalization. Feature in rows x Samples in columns read counts.
    sample_metadata : pd.DataFrame
        Metadata about samples.
    col_concentration : str
        the column name in the metadata that gives DNA concentrations prior library construction. Used to find inverse correlations of contaminant features.
        If None, decontam falls back to the "prevalence" mode (only using blanks), instead of "combined".
    col_sample_type : str
        the column name in the metadata that tells decontam if a sample is a negative control or true biological sample.
    cols_batch : [str]
        List of column names in the metadata, which will be used to group samples into batches.
    name_control_sample: str
        the 'name' of control samples in col_sample_type
    threshold: float
        this indicates the metadata column which will subset the input table
    """
    meta = sample_metadata.copy()
    counts_internal = counts_raw.copy()

    # general sanity checks
    if type(cols_batch) != list:
        cols_batch = [cols_batch]
    check_column_presents(meta, [col_concentration, col_sampletype] + cols_batch)

    # sync counts and metadata + drop samples lacking col information
    (counts_internal, meta) = sync_counts_metadata(counts_internal, meta[([col_concentration] if col_concentration is not None else []) + [col_sampletype] + cols_batch].dropna(axis=0, how='any'))

    # test if all values can be interpreted as concentrations
    if col_concentration is not None:
        meta[col_concentration] = meta[col_concentration].astype(float)
        if meta[col_concentration].min() < 0:
            raise ValueError("Some concentrations are negative!")

    env_types = meta[col_sampletype].unique()
    if len(env_types) > 2:
        raise ValueError("You have %i different sample types: '%s'. Better use decontam per environment and/or remove samples that you don't want to subject to decontam!" % (len(env_types), "', '".join(env_types)))
    if len(env_types) == 1:
        raise ValueError("You only provide samples that you consider blanks, but not a single biological samples!")
    if name_control_sample not in env_types:
        raise ValueError("The identifier '%s' for your negative control samples cannot be found in the the metadata!" % name_control_sample)

    grps = [('all', meta)]
    if cols_batch != []:
        grps = []
        batch_sizes = dict()
        cb = cols_batch
        if len(cols_batch) == 1:
            cb = cols_batch[0]
        for n, g in meta.groupby(cb):
            batch_sizes[n] = g.shape[0]
            batch_controls = g[g[col_sampletype] == name_control_sample]
            if batch_controls.shape[0] < 1:
                raise ValueError("Your batch %s lacks negative control samples!" % str(n))
            if batch_controls.shape[0] == g.shape[0]:
                raise ValueError("Your batch %s consists of only control samples!" % str(n))
            grps.append((n, g))
        empty_batch_sizes = {n: s for (n, s) in batch_sizes.items() if s <= 0}
        if len(empty_batch_sizes) > 0:
            raise ValueError("%i of your batch groups have zero samples!" % len(empty_batch_sizes))

        if 'verbose' not in executor_args:
            verbose = sys.stderr
        else:
            verbose = executor_args['verbose']
        if verbose:
            verbose.write("Decontam: splitting into %i batches:\n  - %s\n" % (len(grps), "\n  - ".join([str(n) for (n, g) in grps])))

    def pre_execute(workdir, args):
        with open('%s/rep-seq.fasta' % (workdir), 'w') as f:
            for seq in args['counts'].index:
                f.write('>%s\n%s\n' % (seq, seq))

        for i, (batchname, g) in enumerate(grps):
            grp_counts = args['counts'].loc[:, g.index]
            grp_counts = grp_counts[grp_counts.sum(axis=1) > 0]
            pandas2biom('%s/counts_%i.biom' % (workdir, i), grp_counts)

            g.to_csv('%s/metadata_%i.tsv' % (workdir, i), sep="\t", index_label="sample_name")

    def commands(workdir, ppn, args):
        commands = []

        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--type "FeatureData[Sequence]" '
             '--output-path %s') %
            ('%s/rep-seq.fasta' % (workdir), '%s/rep-seq.qza' % (workdir)))

        mode, param_concentrations = 'combined', '--p-freq-concentration-column "%s"' % col_concentration
        if col_concentration is None:
            mode, param_concentrations = 'prevalence', ''
        for i, (batchname, g) in enumerate(grps):
            commands.append(
                ('qiime tools import '
                 '--input-path %s '
                 '--type "FeatureTable[Frequency]" '
                 '--output-path %s') %
                ('%s/counts_%i.biom' % (workdir, i), '%s/counts_%i' % (workdir, i)))

            commands.append(
                ('qiime quality-control decontam-identify '
                 '--i-table %s '
                 '--m-metadata-file %s '
                 '--p-method %s '
                 ' %s '
                 '--p-prev-control-column "%s" '
                 '--p-prev-control-indicator "%s" '
                 '--o-decontam-scores %s') %
                ('%s/counts_%i.qza' % (workdir, i),
                 '%s/metadata_%i.tsv' % (workdir, i),
                 mode,
                 param_concentrations,
                 col_sampletype,
                 args['name_control_sample'],
                 '%s/decontam-score_%i.qza' % (workdir, i)))

            commands.append(
                ('qiime tools export '
                 '--input-path %s/decontam-score_%i.qza '
                 '--output-path %s/decontam_results_%i/')
                % (workdir, i, workdir, i))

        return commands

    def post_execute(workdir, args):
        results = []
        batch_counts = []
        stats = []
        for i, (batchname, g) in enumerate(grps):
            batch_counts.append(biom2pandas('%s/counts_%i.biom' % (workdir, i)))
            res_decontam = pd.read_csv('%s/decontam_results_%i/stats.tsv' % (workdir, i), sep="\t", index_col=0)
            res = res_decontam.merge(batch_counts[i].sum(axis=1).rename('reads'), left_index=True, right_index=True)
            for (colname, value) in zip(cols_batch, list(batchname)):
                res[colname] = value
            res['batch_grp'] = i
            results.append(res)

            stat = {
                'affected_samples': batch_counts[i].columns,
                'total_num_asvs': res.shape[0],
                'total_num_reads': res['reads'].sum(),
                'non_plotted_num_reads': res[pd.isnull(res['p'])]['reads'].sum(),
                'batch_name': batchname,
                'batch_grp': i,
                'num_control_samples': g[g[col_sampletype] == name_control_sample].shape[0],
                'name_control_samples': name_control_sample,
                'num_biol_samples': g[g[col_sampletype] != name_control_sample].shape[0],
                'name_biol_samples': g[g[col_sampletype] != name_control_sample][col_sampletype].unique()[0]
                }
            for (colname, value) in list(zip(cols_batch, batchname)):
                stat.update({colname: value})
            stats.append(stat)
        stats = pd.DataFrame(stats)

        return {'decontam': pd.concat(results), 'batch_counts': batch_counts, 'stats': stats}

    def post_cache(cache_results):
        if 'verbose' not in executor_args:
            verbose = sys.stderr
        else:
            verbose = executor_args['verbose']

        # compute these stats dynamically, to account for changing threshold
        for i, (batchname, g) in enumerate(grps):
            res = cache_results['results']['decontam'][cache_results['results']['decontam']['batch_grp'] == i]
            idx_batch = cache_results['results']['stats'][cache_results['results']['stats']['batch_grp'] == i].index[0]
            cache_results['results']['stats'].at[idx_batch, 'lost_asvs'] = res[res['p'] < threshold].index
            cache_results['results']['stats'].loc[idx_batch, 'lost_num_asvs'] = len(res[res['p'] < threshold].index)
            cache_results['results']['stats'].loc[idx_batch, 'percent_lost_asvs'] = len(res[res['p'] < threshold].index) / res.shape[0] * 100
            cache_results['results']['stats'].loc[idx_batch, 'lost_num_reads'] = res[res['p'] < threshold]['reads'].sum()
            cache_results['results']['stats'].loc[idx_batch, 'percent_lost_reads'] = res[res['p'] < threshold]['reads'].sum() / res['reads'].sum() * 100

        if verbose:
            verbose.write('  loosing %i of %i = %.2f%% features\n  loosing %i of %i = %.2f%% reads\n' % (
                cache_results['results']['stats']['lost_num_asvs'].sum(), cache_results['results']['stats']['total_num_asvs'].sum(), cache_results['results']['stats']['lost_num_asvs'].sum() / cache_results['results']['stats']['total_num_asvs'].sum() * 100,
                cache_results['results']['stats']['lost_num_reads'].sum(), cache_results['results']['stats']['total_num_reads'].sum(), cache_results['results']['stats']['lost_num_reads'].sum() / cache_results['results']['stats']['total_num_reads'].sum() * 100))

        SIZE = 5
        fig, axes = plt.subplots(len(grps), 3, figsize=(SIZE * 3, SIZE * len(grps)))
        fig.subplots_adjust(hspace=0.4, wspace=0.5)

        num_bins = 50
        tax_colors = dict()
        for i, (batchname, g) in enumerate(grps):
            stats = cache_results['results']['stats'][cache_results['results']['stats']['batch_grp'] == i]

            res = cache_results['results']['decontam'][cache_results['results']['decontam']['batch_grp'] == i]
            ax = None
            if len(grps) > 1:
                ax = axes[i][0]
            else:
                ax = axes[0]
            for tcont in ['contaminant', 'non-contaminant']:
                data = res[res['p'] < threshold]
                if tcont == 'non-contaminant':
                    data = res[res['p'] >= threshold]
                _ = ax.hist(data['p'], bins=num_bins, range=(0, 1), weights=data['reads'], log=True, facecolor='red' if tcont == 'contaminant' else 'blue' , rwidth=0.88, label=tcont[0].upper() + tcont[1:] + ' Reads')
            ax.axvline(x=threshold, label='Threshold', color='black', linestyle='dashed')
            ax.set_ylabel('Number of Reads')
            ax.set_xlabel('Score')
            if i == 0:
                ax.legend()
            ax.set_title('%s\n%i Non-Contaminant reads with p=NA (not plotted)' % (str(batchname), stats['non_plotted_num_reads'].iloc[0]))

            ax = None
            if len(grps) > 1:
                ax = axes[i][1]
            else:
                ax = axes[1]
            data = cache_results['results']['decontam'][(cache_results['results']['decontam']['batch_grp'] == i) & pd.notnull(cache_results['results']['decontam']['p'])]
            sum_reads = data['reads'].sum()
            lost = []
            for mybin in np.linspace(0, 1, num=num_bins + 1):
                cont = data[data['p'] < mybin]
                lost.append({
                    'accum_reads': cont['reads'].sum(),
                    'accum_asvs': cont.shape[0],
                    'accum_norm_reads': cont['reads'].sum() / sum_reads,
                    'accum_norm_asvs': cont.shape[0] / data.shape[0],
                    'max_p': mybin, 'type': 'contaminant'})
            lost = pd.DataFrame(lost)
            ln_reads = ax.plot(lost['max_p'].values, lost['accum_reads'], label='Number of Reads', color='orange')
            ax.set_ylabel('Number of Reads')
            rax = ax.twinx()
            ln_asvs = rax.plot(lost['max_p'].values, lost['accum_asvs'], label='Number of ASVs', color='green')
            rax.set_ylabel('Number of ASVs')
            ln_thresh = ax.axvline(x=threshold, label='Threshold', color='black', linestyle='dashed')
            comb = ln_reads + ln_asvs
            ax.legend(comb, [l.get_label() for l in comb], loc=0)
            ax.set_xlabel("Score")
            ax.set_title('loosing %i of %i = %.2f%% features\nloosing %i of %i = %.2f%% reads' % (
                stats['lost_num_asvs'].iloc[0], stats['total_num_asvs'].iloc[0], stats['percent_lost_asvs'].iloc[0],
                stats['lost_num_reads'].iloc[0], stats['total_num_reads'].iloc[0], stats['percent_lost_reads'].iloc[0]
            ))

            ax = None
            if len(grps) > 1:
                ax = axes[i][2]
            else:
                ax = axes[2]
            taxonomy_cont = taxonomy.copy()
            taxa_contaminants = set(data[data['p'] < threshold].index)
            taxonomy_cont.loc[list(set(taxonomy_cont.index) - taxa_contaminants)] = '; '.join(['%s__non-contaminant' % r[0].lower().replace('k', 'd') for r in settings.RANKS])
            taxa_contaminants = [t for t in collapseCounts_objects(cache_results['results']['batch_counts'][i], rank, taxonomy_cont, out=None)[0].index if '__non-contaminant' not in t]
            _, _, _, _, tax_colors = plotTaxonomy(cache_results['results']['batch_counts'][i], meta.loc[cache_results['results']['batch_counts'][i].columns, :], rank=rank, file_taxonomy=taxonomy_cont, ax=ax, minreadnr=1, plottaxa=taxa_contaminants, out=None, colors=tax_colors, group_l1=col_sampletype)
            # ax.set_title('using %i "%s" samples' % (stats['num_control_samples'], stats['name_control_samples'].values[0]))
            # ax.set_xlabel('%i "%s" samples' % (stats['num_biol_samples'], stats['name_biol_samples'].values[0]))

        cache_results['figure'] = fig

        return cache_results

    return _executor('decontam',
                     {'counts': counts_internal.fillna(0.0),
                      'sample_metadata': meta,
                      'name_control_sample': name_control_sample,
                      },
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=environment,
                     ppn=ppn,
                     pmem=pmem,
                     **executor_args)



# hm, what happens with ASVs that have close to 10 reads only? If we chunk, thus number might be too low in each chunk. Should I switch to deblur workflow and do merging completely myself?
def deblur(dir_fastqs:str, trimlength:int=150, min_reads=10,
           pattern_fwdfiles:str="*_R1_001.fastq.gz",
           pmem:str='2GB', walltime={'pre': '0:10:00', 'main': '0:59:00', 'post': '10:00:00'},
           ppn={'pre': 1, 'main': 1, 'post': 1},
           **executor_args):
    """Executes deblur on all fastq.gz files in the dir_fastqs in a highly parallel fashion.

    Parameters
    dir_fastq : str
        Filepath to directory containing fastq files that shall be deblurred.
    trimlength : int
        Number of nucleotides per read used for ASV calling.
    pattern_fwdfiles : str
        Unix pattern identify fastq files.

    Returns
    -------

    Notes
    -----
    ppn specifies number of fastq files that shall be processed by one deblur job.
    However, if you provide more fastq files, an array job is executed on the slurm-
    cluster, such that you can have MUCH more fastq files being processed in parallel.
    """
    # obtain list of input files
    input_fastqs = sorted(glob(os.path.join(dir_fastqs, pattern_fwdfiles)))
    if len(input_fastqs) <= 0:
        raise ValueError("Not a single file found. Please double check your dir_fastq directory '%s' and/or your globbing pattern '%s'" % (dir_fastqs, pattern_fwdfiles))

    def pre_execute(workdir, args):
        os.makedirs('%s/deblur_working_dir' % workdir, exist_ok=True)
        os.makedirs('%s/inputs' % workdir, exist_ok=True)

        exp_samplenames = []
        # link input fastq files, but only fwd
        # ensure that bcl2fastq suffixed to sample names are chopped of, e.g. _S75_L001_R1_001
        for fp in input_fastqs:
            cleaned_samplename = re.sub(r"_S\d+(_L00\d)?_R[12]_001", "", os.path.basename(fp))
            exp_samplenames.append((os.path.abspath(fp), re.sub(r"\.f(ast)?q\.gz$", "", cleaned_samplename)))
            fp_target = os.path.join(workdir, 'inputs', cleaned_samplename)
            if not os.path.exists(fp_target):
                # Input files as softlinks are a bit problematic, as deblur resolves those links
                # to their original sources and uses the source filename as sample_name.
                # We therefore need to create a hard- (not a soft-) link to the original
                # fastq file and use the filename of the provided link to ensure this
                # one is used in the resulting biom file
                os.link(os.path.realpath(fp), fp_target)
        with open('%s/samples.txt' % workdir, 'w') as f:
            for sample in exp_samplenames:
                f.write(';'.join(list(sample)) + '\n')

        # builds default pos and neg sortmerna databases
        with open('%s/script_deblur_pre.py' % workdir, 'w') as f:
            f.write("""
import logging
from deblur.support_files import pos_db, neg_db
from deblur.workflow import build_index_sortmerna, start_log

start_log(level=2 * 10, filename='%s/deblur.pre.log')
print("all_db is ", build_index_sortmerna([neg_db], "%s/deblur_working_dir"))
build_index_sortmerna([pos_db], "%s/deblur_working_dir")
            """ % (workdir, workdir, workdir))

        with open('%s/script_deblur_main.py' % workdir, 'w') as f:
            f.write("""
import sys
import logging
import os
from deblur.support_files import pos_db, neg_db
from deblur.workflow import launch_workflow, start_log
from deblur.deblurring import get_default_error_profile

start_log(level=2 * 10, filename='%s/deblur.main.' + os.path.basename(sys.argv[1]) + '.log')
logger = logging.getLogger(__name__)

launch_workflow(sys.argv[1], "%s/deblur_working_dir",
                mean_error=0.005,
                error_dist=get_default_error_profile(),
                indel_prob=0.01,
                indel_max=3,
                trim_length=%i,
                left_trim_length=0,
                min_size=2,
                ref_fp=[neg_db],  # Using default negative filtering file
                ref_db_fp=["%s/deblur_working_dir/artifacts"],  # resulting filepath of build_index_sortmerna() with neg_db
                threads_per_sample=1)
            """ % (workdir, workdir, args['trimlength'], workdir))

        with open('%s/script_deblur_post.py' % workdir, 'w') as f:
            f.write("""
from deblur.support_files import pos_db, neg_db
from deblur.workflow import get_files_for_table, create_otu_table, remove_artifacts_from_biom_table, start_log
import logging
from os.path import join

start_log(level=2 * 10, filename='%s/deblur.post.log')
logger = logging.getLogger(__name__)

output_dir = "%s"
min_reads = %i

working_dir = join(output_dir, "deblur_working_dir")

# Merge chimera cleaned fasta files to a single biom table
output_filename = 'all.biom'
output_fp = join(output_dir, output_filename)
outputfasta_filename = 'all.seqs.fa'
outputfasta_fp = join(output_dir, outputfasta_filename)

samples = get_files_for_table(working_dir)
create_otu_table(output_fp, samples,
                 outputfasta_fp=outputfasta_fp, minreads=min_reads)

# also create biom tables with
# only sequences matching the pos_ref_fp sequences (reference-hit.biom)
# and only sequences not matching the pos_ref_fp sequences
# (reference-non-hit.biom)
tmp_files = remove_artifacts_from_biom_table(output_fp, outputfasta_fp,
                                             [pos_db], output_dir,
                                             ["%s/deblur_working_dir/88_otus"],
                                             threads=%i)

logger.info('deblur workflow finished')
logger.info('output saved to ' + output_fp)
logger.info('------------------')
""" % (workdir, workdir, args['min_reads'], workdir, ppn['post']))

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        # build sortmerna indices with a fake sample
        commands['pre'].append('python %s/script_deblur_pre.py' % workdir)

        commands['main'].append((
            'var_sample=`head -n ${%s} %s/samples.txt | '
            'tail -n 1 | cut -d ";" -f 1`') % (settings.VARNAME_PBSARRAY, workdir))
        commands['main'].append('python %s/script_deblur_main.py ${var_sample}' % workdir)

        commands['post'].append('python %s/script_deblur_post.py')

        return commands

    def post_execute(workdir, args):
        results = dict()

        for biomtype in ['all.biom', 'reference-hit.biom', 'reference-non-hit.biom']:
            results[biomtype] = biom2pandas('%s/%s' % (workdir, biomtype))

        return results

    return _executor('deblur',
                     {'dir_fastqs': os.path.abspath(dir_fastqs),
                      'hash_filenames': ','.join(map(os.path.basename, input_fastqs)),  # a hack to make the cache sensitive to file name (proxy for sample name) sensitive
                      'trimlength': trimlength,
                      'min_reads': min_reads,
                      'pattern_fwdfiles': pattern_fwdfiles,
                      },
                     pre_execute,
                     commands,
                     post_execute,
                     environment=settings.QIIME2_ENV,
                     ppn=1,
                     pmem=pmem,
                     walltime=walltime,
                     array=len(input_fastqs),
                     **executor_args)
