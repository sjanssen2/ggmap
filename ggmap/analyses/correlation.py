import os
import re
import sys
import json

import numpy as np
import pandas as pd

from ggmap import settings
from ggmap.execute import _executor


def _parse_cmpcat_table(lines, fieldname):
    header = lines[0].split()
    columns = lines[1].replace(' < ', '  ').split()
    columns[0] = fieldname
    residuals = lines[2].split()
    residuals[0] = fieldname  # + '_residuals'
    res = []
    for (_type, line) in zip(['field', 'residuals'], [columns, residuals]):
        r = dict()
        r['type'] = _type
        i = 0
        for name in ['field'] + header:
            if _type == 'residuals':
                if name in ['F.Model', 'Pr(>F)', 'F_value', 'F', 'N.Perm']:
                    r[name] = np.nan
                    continue
            r[name] = line[i]
            i += 1
        res.append(r)
    return pd.DataFrame(res).loc[:, ['field', 'type'] + header]


def _parse_adonis(filename, fieldname='unnamed'):
    """Parse the R result of an adonis test.

    Parameters
    ----------
    filename : str
        Filepath to R adonis output.
    fieldname: str
        Name for the field that has been tested.

    Returns
    -------
        Pandas.DataFrame holding adonis results.
        Two rows: first is the tested field, second the residuals."""
    f = open(filename, 'r')
    lines = f.readlines()
    f.close()
    res = _parse_cmpcat_table(lines[9:12], fieldname)
    res['method'] = 'adonis'

    return res


def _parse_permdisp(filename, fieldname='unnamed'):
    f = open(filename, 'r')
    lines = f.readlines()
    f.close()

    # fix header names, i.e. remove white spaces for later splitting
    for i in [3, 12]:
        lines[i] = lines[i]\
            .replace('Sum Sq', 'Sum_Sq')\
            .replace('Mean Sq', 'Mean_Sq')\
            .replace('F value', 'F_value')
    upper = _parse_cmpcat_table(lines[3:6], fieldname)
    upper['method'] = 'permdisp'
    upper['kind'] = 'observed'
    lower = _parse_cmpcat_table(lines[12:15], fieldname)
    lower['method'] = 'permdisp'
    lower['kind'] = 'permuted'
    lower = lower.rename(columns={'F': 'F_value'})

    return pd.concat([upper, lower])


def _parse_permanova(filename, fieldname='unnamed'):
    res = pd.read_csv(filename, sep='\t', header=None).T
    res.columns = res.iloc[0, :]
    res = res.iloc[1:, :]
    del res['method name']
    res['method'] = 'permanova'
    res['field'] = fieldname
    return res


def compare_categories(beta_dm, metadata,
                       methods=['adonis', 'permanova', 'permdisp'],
                       num_permutations=999, **executor_args):
    """Tests for significance of a metadata field regarding beta diversity.

    Parameters
    ----------
    beta_dm : skbio.stats.distance._base.DistanceMatrix
        The beta diversity distance matrix for the samples
    metadata : pandas.DataFrame
        Metadata columns to be checked for variation.
    methods : [str]
        Default: ['adonis', 'permanova', 'permdisp'].
        Choose from ['adonis', 'permanova', 'permdisp'].
        The statistical test that should be applied.
    num_permutations : int
        Number of permutations to use for permanova test.

    Returns
    -------
    """
    def pre_execute(workdir, args):
        dm = args['beta_dm']
        meta = args['metadata']
        # only use samples present in both:
        # the distance metrix and the metadata
        idx = set(dm.ids) & set(meta.index)
        # make sure both objects have the same sorting of samples
        dm = dm.filter(idx, strict=False)
        meta = meta.loc[idx, :]

        dm.write(workdir + '/beta_distances.txt')
        meta.to_csv(workdir + '/meta.tsv',
                    sep="\t", index_label="#SampleID", header=True)
        f = open(workdir + '/fields.txt', 'w')
        f.write("\n".join(meta.columns)+"\n")
        f.close()

    def commands(workdir, ppn, args):
        commands = []

        commands.append('module load %s' % settings.R_MODULE)
        commands.append('cd %s' % workdir)
        for method in args['methods']:
            commands.append(
                ('compare_categories.py --method %s '
                 '-i %s/beta_distances.txt '
                 '-m %s/meta.tsv '
                 '-c `cat fields.txt | head -n ${%s} '
                 '| tail -n 1` '
                 '-o %s/res%s_`cat fields.txt | head -n ${%s} '
                 '| tail -n 1`/ '
                 '-n %i') %
                (method, workdir, workdir, settings.VARNAME_PBSARRAY, workdir, method, settings.VARNAME_PBSARRAY, num_permutations))

        return commands

    def post_execute(workdir, args):
        merged = dict()

        ms = zip(['adonis', 'permdisp', 'permanova'],
                 [_parse_adonis, _parse_permdisp, _parse_permanova])
        for (name, method) in list(ms):
            merged[name] = []
            for field in args['metadata'].columns:
                filename_result = '%s/res%s_%s/%s_results.txt' % (
                    workdir, name, field, name)
                if os.path.exists(filename_result):
                    merged[name].append(method(filename_result, field))
            if len(merged[name]) > 0:
                merged[name] = pd.concat(merged[name])
        return merged

    if type(metadata) == pd.core.series.Series:
        metadata = metadata.to_frame()

    return _executor('cmpcat',
                     {'beta_dm': beta_dm,
                      'metadata': metadata,
                      'num_permutations': num_permutations,
                      'methods': sorted(methods)},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=1,
                     array=len(range(0, metadata.shape[1])),
                     **executor_args)


def correlation_diversity_metacolumns(metadata, categorial, alpha_diversities,
                                      beta_diversities,
                                      **executor_args):
    """
    Parameters
    ----------
    metadata : pd.DataFrame
    categorial : [str]
        List of column names that contain categorial data
    alpha_diversities : pd.DataFrame
    beta_diversities : dict{name, skbio.distanceMatrix}
    """
    METHODS_ALPHA = ['pearson', 'spearman']
    METHODS_BETA = ['permanova', 'anosim']
    FAKE_COL = '__fake_qiime2_numcol'

    def pre_execute(workdir, args):
        # basic tests
        if len(set(args['cols_cat']) - set(args['meta'].columns)) > 0:
            raise ValueError(('Not all columns of metadata table are described'
                              ' in categorial or nonCategorial!'))

        # write alpha diversity values into files
        if args['alpha'] is not None:
            for metric in args['alpha'].keys():
                args['alpha'][metric].to_frame().to_csv(
                    '%s/alpha_%s.tsv' % (workdir, metric), sep="\t")
        if args['beta'] is not None:
            # write beta diversity matrices into files
            for metric in args['beta'].keys():
                args['beta'][metric].write(
                    '%s/beta_%s.tsv' % (workdir, metric))
        # escape values that Qiime2 might identify as numeric
        for c in args['cols_cat']:
            args['meta'][c] = args['meta'][c].apply(
                lambda x: '_%s' % x if not str(x).startswith('_') else x)
        # escape chars like /
        for c in args['cols_cat']:
            args['meta'][c] = args['meta'][c].apply(
                lambda x: x.replace('/', '_'))

        # write metadata into file
        # add one numeric fake column to make q2 visualizer operate correctly
        if FAKE_COL in args['meta'].columns:
            raise ValueError("Column name clash!")
        m = args['meta']
        m[FAKE_COL] = list(range(m.shape[0]))
        m.to_csv(
            '%s/meta.tsv' % workdir, sep='\t', index_label='sample_name')

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        # import beta distance matrix into Qiime2 artifacts
        if args['beta'] is not None:
            for metric in args['beta'].keys():
                commands['pre'].append(
                    ('qiime tools import'
                     ' --input-path %s/beta_%s.tsv'
                     ' --output-path %s/beta_%s.qza'
                     ' --type "DistanceMatrix"') % (
                        workdir, metric, workdir, metric))

        array_i = 1
        if args['beta'] is not None:
            for metric in args['beta'].keys():
                for column in args['cols_cat']:
                    for method in METHODS_BETA:
                        commands['main'].append(
                            ('if [ ${%s} -eq %i ]; then qiime diversity beta-group-significance '
                             '--i-distance-matrix %s/beta_%s.qza '
                             '--m-metadata-file %s/meta.tsv '
                             '--m-metadata-column %s '
                             '--p-method %s '
                             '--output-dir %s/beta-group-significance_%s_%s_%s/; fi') % (
                                settings.VARNAME_PBSARRAY, array_i,
                                workdir, metric,
                                workdir,
                                column,
                                method,
                                workdir, metric, column, method))
                        commands['main'].append(
                             ('if [ ${%s} -eq %i ]; then qiime tools export '
                             '--input-path %s/beta-group-significance_%s_%s_%s/visualization.qzv '
                             '--output-path %s/beta-group-significance_%s_%s_%s/raw/; fi') % (
                                settings.VARNAME_PBSARRAY, array_i,
                                workdir, metric, column, method,
                                workdir, metric, column, method))
                        array_i += 1

        # store alpha diversities as Qiime2 artifacts
        if args['alpha'] is not None:
            for metric in args['alpha'].keys():
                commands['pre'].append(
                    ('qiime tools import '
                     '--input-path %s/alpha_%s.tsv '
                     '--output-path %s/alpha_%s.qza '
                     '--type "SampleData[AlphaDiversity]"') % (
                        workdir, metric, workdir, metric))
                commands['main'].append(
                    ('if [ ${%s} -eq %i ]; then qiime diversity alpha-group-significance '
                     '--i-alpha-diversity %s/alpha_%s.qza '
                     '--m-metadata-file %s/meta.tsv '
                     '--output-dir %s/alpha-group-significance_%s/; fi') % (
                        settings.VARNAME_PBSARRAY, array_i,
                        workdir, metric, workdir, workdir, metric))
                commands['main'].append(
                    ('if [ ${%s} -eq %i ]; then qiime tools export '
                     '--input-path %s/alpha-group-significance_%s/'
                     'visualization.qzv '
                     '--output-path %s/alpha-group-significance_%s/raw/; fi') % (
                        settings.VARNAME_PBSARRAY, array_i,
                        workdir, metric, workdir, metric))
                array_i += 1
            for metric in args['alpha'].keys():
                for method in METHODS_ALPHA:
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then qiime diversity alpha-correlation '
                         '--i-alpha-diversity %s/alpha_%s.qza '
                         '--m-metadata-file %s/meta.tsv '
                         '--p-method %s '
                         '--output-dir %s/alpha-correlation_%s_%s/; fi') % (
                            settings.VARNAME_PBSARRAY, array_i,
                            workdir, metric, workdir, method,
                            workdir, metric, method))
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then qiime tools export '
                         '--input-path %s/alpha-correlation_%s_%s/'
                         'visualization.qzv '
                         '--output-path %s/alpha-correlation_%s_%s/raw/; fi') % (
                            settings.VARNAME_PBSARRAY, array_i,
                            workdir, metric, method, workdir, metric, method))
                    array_i += 1

        return commands

    def post_execute(workdir, args):
        # file content is not strictly json. some HTML content contains double
        # quotes enclosed by single quotes. My strategy: remove all HTML context
        # then convert all single quotes into double quotes and parse as json
        regex = re.compile(r"\<table.*?\<\/table\>")

        results = []
        if args['alpha'] is not None:
            for metric in args['alpha'].keys():
                fp_asig = '%s/alpha-group-significance_%s/raw/' % (workdir, metric)
                for _, _, files in os.walk(fp_asig):
                    for file in files:
                        if file.startswith('column-') and file.endswith('.jsonp'):
                            column = '.'.join(("-".join(
                                file.split('-')[1:])).split('.')[:-1])
                            with open('%s/%s' % (fp_asig, file), 'r') as f:
                                # read file content
                                content = "".join(f.readlines())

                                # convert ' within quotes into _, can be part
                                # of metadata values like: Bechterew's disease
                                def replace_inside_quotes(match):
                                    return match.group(0).replace("'", "_")
                                content = re.sub(r'"[^"]*"', replace_inside_quotes, content)

                                # convert ' into "
                                content = content.replace("'", '"')
                                # remove load_data( ... ); wrapping
                                content = '[%s]' % content[len('load_data('):-2]
                                # remove HTML table with single and double quotes
                                content = regex.sub("", content)

                                testres = None
                                for entry in json.loads(content):
                                    if (type(entry) == dict) and len(set(['H','p']) & set(entry.keys())) >= 2:
                                        testres = entry
                                        break

                                assert(testres['p'] >= 0)
                                results.append({'div': 'alpha',
                                                'type': 'group-significance',
                                                'metric': metric,
                                                'column': column,
                                                'test-statistic': testres['H'],
                                                'test statistic name': 'H',
                                                'p-value': testres['p'],
                                                'test':
                                                'Kruskal-Wallis (all groups)'})
                    break

                regexAt = r'"testStat":\s+"?(-?\d*\.\d+|nan)"?'
                regexAp = r'"pVal":\s+"?(\d*\.\d+)"?'
                regexAs = r'"sampleSize":\s+"?(\d+)"?'
                for method in ['pearson', 'spearman']:
                    fp_acorr = '%s/alpha-correlation_%s_%s/raw/' % (
                        workdir, metric, method)
                    for _, _, files in os.walk(fp_acorr):
                        for file in files:
                            if file.startswith('column-') and \
                                    file.endswith('.jsonp'):
                                column = '.'.join(("-".join(
                                    file.split('-')[1:])).split('.')[:-1])
                                with open('%s/%s' % (fp_acorr, file), 'r') as f:
                                    content = "\n".join(f.readlines())
                                    results.append({'div': 'alpha',
                                                    'type': 'correlation',
                                                    'metric': metric,
                                                    'column': column,
                                                    'test-statistic':
                                                    re.findall(regexAt,
                                                               content)[0],
                                                    'p-value':
                                                    re.findall(regexAp,
                                                               content)[0],
                                                    'sampleSize':
                                                    re.findall(regexAs,
                                                               content)[0],
                                                    'test': method})
                    break

        regexBtn = r'<th>test statistic name</th>\s*<td>(.+?)</td>'
        regexBss = r'<th>sample size</th>\s*<td>(.+?)</td>'
        regexBts = r'<th>test statistic</th>\s*<td>(.+?)</td>'
        regexBpv = r'<th>p-value</th>\s*<td>(.+?)</td>'
        regexBnp = r'<th>number of permutations</th>\s*<td>(.+?)</td>'
        regexBng = r'<th>number of groups</th>\s*<td>(.+?)</td>'
        if args['beta'] is not None:
            for metric in args['beta'].keys():
                for method in ['permanova', 'anosim']:
                    for _, dirs, _ in os.walk(workdir):
                        for dir in dirs:
                            if dir.startswith(
                                    'beta-group-significance_%s' % metric) and \
                                    dir.endswith(method):
                                column = dir[
                                    len('beta-group-significance_%s' % metric) +
                                    1: -1 * (len(method)+1)]
                                with open('%s/%s/raw/index.html' % (
                                        workdir, dir), 'r') as f:
                                    content = ("".join(f.readlines()).replace(
                                        '\n', ''))
                                    results.append({'div': 'beta',
                                                    'type': 'group-significance',
                                                    'metric': metric,
                                                    'column': column,
                                                    'test statistic name':
                                                    re.findall(regexBtn,
                                                               content)[0],
                                                    'sampleSize':
                                                    re.findall(regexBss,
                                                               content)[0],
                                                    'test-statistic':
                                                    re.findall(regexBts,
                                                               content)[0],
                                                    'p-value':
                                                    re.findall(regexBpv,
                                                               content)[0],
                                                    'number of permutations':
                                                    re.findall(regexBnp,
                                                               content)[0],
                                                    'number of groups':
                                                    re.findall(regexBng,
                                                               content)[0],
                                                    'test': method})
                        break

        # add information about those columns of the metadata that have not
        # been tested because all their values were the same.
        for col in args['cols_onevalue']:
            results.append({'type': 'unique value',
                            'column': col,
                            'test statistic name': 'not executed',
                            'p-value': 1.0,
                            'test': 'not executed'})

        pd_results = pd.DataFrame(results)
        pd_results['p-value'] = pd_results['p-value'].apply(
            lambda x: np.nan if x == 'nan' else x).astype(float)

        if FAKE_COL in pd_results.columns:
            del pd_results[FAKE_COL]

        return pd_results

    # synchronize samples across metadata, alpha and beta diversity to the
    # smallest shared group
    idx_samples = set(metadata.index)
    if alpha_diversities is not None:
        idx_samples &= set(alpha_diversities.index)
    for metric in beta_diversities.keys():
        idx_samples &= set(beta_diversities[metric].ids)
    if (len(idx_samples) < metadata.shape[0]) |\
            ((alpha_diversities is not None) and (len(idx_samples) < alpha_diversities.shape[0])) |\
            any([len(idx_samples) < m.shape[0]
                 for m in beta_diversities.values()]):
        verbose = sys.stderr
        if 'verbose' in executor_args.keys():
            if executor_args['verbose'] is None:
                verbose = None
        if verbose is not None:
            verbose.write(
                'Reducing analysis to %i samples.\n' % len(idx_samples))

    idx_samples = list(idx_samples)
    # find columns that a) have only one value for all samples ...
    cols_onevalue = [col
                     for col in metadata.columns
                     if len(metadata.loc[idx_samples, col].unique()) == 1]
    # ... or b) are categorial, but have different values for all samples
    cols_alldiff = [col
                    for col in categorial
                    if len(metadata.loc[idx_samples, col].unique()) ==
                    metadata.loc[idx_samples, col].shape[0]]

    array_alpha = len(alpha_diversities.keys()) * (1 + len(METHODS_ALPHA))
    array_beta = len(beta_diversities.keys()) * \
        len(set(categorial) - set(cols_alldiff) - set(cols_onevalue)) * \
        len(METHODS_BETA)

    return _executor('corr-divmeta',
                     {'alpha': alpha_diversities.loc[idx_samples, :] if alpha_diversities is not None else None,
                      'beta': {k: m.filter(idx_samples)
                               for k, m in beta_diversities.items()},
                      'meta': metadata.loc[idx_samples,
                                           sorted(list(set(metadata.columns) -
                                                       set(cols_onevalue)))]
                      .sort_index(),
                      'cols_cat': sorted(list(set(categorial) -
                                              set(cols_alldiff) -
                                              set(cols_onevalue))),
                      'cols_onevalue': sorted(cols_onevalue)},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=1,
                     array=array_alpha + array_beta,
                     environment=settings.QIIME2_ENV,
                     **executor_args)
