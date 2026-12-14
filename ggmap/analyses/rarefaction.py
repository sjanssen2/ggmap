import os
import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from tqdm import tqdm
from biom.util import biom_open
from biom.table import Table

from ggmap import settings
from ggmap.execute import _executor
from ggmap.snippets import pandas2biom, biom2pandas, adjust_saturation
from ggmap.analyses._common import writeReferenceTree
from ggmap.analyses.diversity import _update_metric_alpha


def _getremaining(counts_sums:pd.Series, sample_grouping:pd.Series=None):
    """Compute number of samples that have at least X read counts.

    Parameters
    ----------
    counts_sum : Pandas.Series
        Reads per sample.
    sample_grouping : pd.Series
        Default: None
        Group samples according to this series.

    Returns
    -------
    Pandas.DataFrame:
        Index = sequencing depths,
        Values = number samples with at least this sequencing depth.
    """
    if (sample_grouping is not None) and (len(set(counts_sums.index) & set(sample_grouping.index)) <= 0):
        raise ValueError("Feature counts and metadata seem to share no sample indices. Have you set your metadata.index correctly?")
    sums = pd.concat([counts_sums, sample_grouping], axis=1, sort=False).dropna()
    if sample_grouping is not None:
        grps = sums.groupby(sample_grouping.name)[0]
    else:
        grps = [('remaining', sums[0])]

    remainings = []
    for grp, g in grps:
        rem = g.shape[0]+1 - g.value_counts().sort_index().cumsum()
        rem.name = grp
        remainings.append(rem)
    remainings = pd.concat(remainings, axis=1)
    if sample_grouping is not None:
        return remainings
    else:
        # 2023-03-06: fillna ... leads to additional horizontal lines when sample group switches, nut sure why I used fillna before?!
        return remainings.ffill().bfill().astype(int)


def _parse_alpha_div_collated(workdir, samplenames):
    """Parse QIIME's alpha_div_collated file for plotting with matplotlib.

    Parameters
    ----------
    workdir : str
        Directory path to workdir which contains all indidually computed alpha
        diversities per rarefaction depth and iteration, i.e. the product of
        rarefaction_curves() execution.
    samplenames : [str]
        The expected sample names. Not necessarily all samples have sufficient
        counts to be covered by all depth, therefore we might otherwise mis
        samples.

    Returns
    -------
    Pandas.DataFrame with the averaged (over all iterations) alpha diversities
    per rarefaction depth per sample.
    """
    res = []
    for dir_alpha in tqdm(next(os.walk(workdir))[1], 'collect rarefaction data'):
        parts = dir_alpha.split('_')
        depth, iteration, metric = parts[1], parts[2], '_'.join(parts[3:])
        # we get parse errors if sample names are only numeric
        # pandas tries to convert to float and migh than map two samples
        # to the same string due to rounding issues
        #alphas = pd.read_csv(
        #    '%s/%s/alpha-diversity.tsv' % (workdir, dir_alpha),
        #    sep="\t", index_col=0)
        alphas = pd.read_csv(
            '%s/%s/alpha-diversity.tsv' % (workdir, dir_alpha),
            sep="\t", dtype=str
        )
        alphas = alphas.set_index(alphas.columns[0])
        alphas = alphas.astype(float)
        alphas = alphas.reindex(index=samplenames).reset_index()
        alphas.columns = ['sample_name', 'value']
        alphas['iteration'] = iteration
        alphas['rarefaction depth'] = depth
        alphas['metric'] = metric
        res.append(alphas)
    pd_res = pd.concat(res)

    final = dict()
    for metric in pd_res['metric'].unique():
        final[metric] = pd_res[pd_res['metric'] == metric].groupby(
            ['sample_name', 'rarefaction depth'])\
            .mean(numeric_only=True)\
            .reset_index()\
            .rename(columns={'value': metric})\
            .loc[:, ['rarefaction depth', 'sample_name', metric]]
        final[metric]['rarefaction depth'] = \
            final[metric]['rarefaction depth'].astype(int)

    return final


def _plot_rarefaction_curves(data, _plot_rarefaction_curves=None,
                             control_sample_names=[],
                             sample_grouping:pd.Series=None,
                             onlyshow=None, plot_max_samples:int=1000,
                             max_depth=None):
    """Plot rarefaction curves along with loosing sample stats + read count
       histogram.

    Parameters
    ----------
    data : dict()
        The result of rarefaction_curves(), i.e. a dict with the three keys
        - metrics
        - remaining
        - readcounts
    control_sample_names : {str}
        Default: [].
        A set of samples that serve as controls, i.e. samples that we are
        willing to loose during rarefaction. Only used for plotting.
    plot_max_samples : int
        By default, each sample will be plotted individually. For huge feature
        tables, this can take very long time and exceed memory. Therefore,
        we prematurely stop iterating samples, once plot_max_samples have
        been plotted.

    Returns
    -------
    Matplotlib figure
    """
    grp_colors = None
    if sample_grouping is not None:
        # check if sample IDs correspond to grouping names
        if len(set(data['readcounts'].index) - set(sample_grouping.index)) > 0:
            raise ValueError("Not all samples in rarefaction grouping got a value!")
        grp_colors = {grp: col
                      for grp, col
                      in zip(sample_grouping.unique(), sns.color_palette() * (int(len(sample_grouping.unique()) / 10)+1))}

    fig, axes = plt.subplots(2+len(data['metrics']) if onlyshow is None else 1,
                             1,
                             figsize=(5, (2+len(data['metrics']))*5) if onlyshow is None else (5, 5),
                             sharex=False)

    # read count histogram
    if onlyshow is None:
        ax = axes[0]
        n, bins, patches = ax.hist(data['readcounts'].fillna(0.0),
                                   50,
                                   facecolor='black',
                                   alpha=0.75)
        ax.set_title('Read count distribution across samples')
        ax.set_xlabel("read counts")
        ax.set_ylabel("# samples")
        ax.get_xaxis().set_major_formatter(
            FuncFormatter(lambda x, p: format(int(x), ',')))

    # loosing samples
    lost = data['remaining'].max().sum() - data['remaining'].sum(axis=1)
    if onlyshow is None:
        ax = axes[1]
        for control in control_sample_names:
            # plot a vertical gray line to indicate one control sample.
            if control in data['readcounts']:
                ax.axvline(x=data['readcounts'].loc[control], color='lightgray')

        for grp, g in data['remaining'].T.iterrows():
            color = None
            if sample_grouping is not None:
                color = grp_colors[grp]
            ax.plot(g.index, g, label=grp, color=color)
            # add an horizontal line for the left region where no samples are lost, since no sample has that little reads
            ax.plot([0, g.index[0]], [g.iloc[0], g.iloc[0]], color=color, lw=2)
        if sample_grouping is not None:
            ax.legend(title=sample_grouping.name, bbox_to_anchor=(1.05, 1))
        else:
            ax.plot(lost.index, lost, label='lost')

        ax.set_xlabel("rarefaction depth")
        ax.set_ylabel("# samples")
        ax.set_title('How many of the %i samples do we loose?' %
                     data['readcounts'].shape[0])
        ax.get_xaxis().set_major_formatter(
            FuncFormatter(lambda x, p: format(int(x), ',')))

    lostHalf = abs(data['remaining'].sum(axis=1) - lost)
    lostHalf = lostHalf[lostHalf == lostHalf.min()].index[0]
    maxX = lostHalf * 1.1

    if maxX < data['metrics'][list(data['metrics'].keys())[0]]['rarefaction depth'].mean():
        maxX = data['metrics'][list(data['metrics'].keys())[0]]['rarefaction depth'].max() * 1.1
    if max_depth is not None:
        # if user gives maximal rarefaction depth (which is NOT the default),
        # also plot this region!
        maxX = max_depth * 1.1
    if onlyshow is None:
        ax.set_xlim(0, maxX)

    for i, metric in enumerate(sorted(data['metrics'].keys())):
        ax = None
        if onlyshow is not None:
            if metric != onlyshow:
                continue
            else:
                ax = axes
        else:
            ax = axes[i+2]

        # using different drawing methods for normal grouping by sample name and alternative grouping due to speed
        if sample_grouping is None:
            num_total_samples = data['metrics'][metric]['sample_name'].unique().shape[0]
            num_skipped_samples = num_total_samples - plot_max_samples
            for ns, (sample, g) in enumerate(data['metrics'][metric].groupby('sample_name')):
                gsorted = g.sort_values('rarefaction depth')
                ax.errorbar(
                    gsorted['rarefaction depth'],
                    gsorted[gsorted.columns[-1]])
                if ns >= plot_max_samples:
                    if i == 0:
                        print(("Abort plotting rarefaction curves, as data for %i have already been visualized.\n"
                               "Note that you miss additional %i (=%.1f%%) samples!\n"
                               "Either increase parameter 'plot_max_samples', but this will result in time and memory demanding computations.\n"
                               "Alternatively, group samples by metadata - "
                               "as each group only result in ONE line (with error bars).") % (
                                plot_max_samples,
                                num_skipped_samples,
                                num_skipped_samples / num_total_samples * 100))
                    ax.set_title("Skipped %i of %i (=%.1f%%) samples!" % (num_skipped_samples, num_total_samples, num_skipped_samples / num_total_samples * 100))
                    break
        else:
            grps = data['metrics'][metric].merge(sample_grouping, left_on='sample_name', right_index=True).groupby(sample_grouping.name)
            for grp, g in grps:
                d = g.groupby('rarefaction depth')[metric].describe()
                d = d[d['count'] > 0]
                if d.shape[0] > 0:
                    ax.errorbar(d.index, d['mean'], yerr=[e if pd.notnull(e) else 0 for e in d['std']], label=grp, color=grp_colors[grp], ecolor=adjust_saturation(grp_colors[grp], 0.9))
            if i == 0:
                ax.legend(title=sample_grouping.name, bbox_to_anchor=(1.05, 1))
        ax.set_ylabel(metric)
        ax.set_xlabel('rarefaction depth')
        ax.set_xlim(0, maxX)
        ax.get_xaxis().set_major_formatter(
            FuncFormatter(lambda x, p: format(int(x), ',')))

    return fig


def rarefaction_curves(counts,
                       metrics=["PD_whole_tree", "shannon", "observed_features"],
                       num_steps=20, reference_tree=None, max_depth=None,
                       min_depth=1000, num_iterations=10,
                       control_sample_names=[], fix_zero_len_branches=False,
                       sample_grouping:pd.Series=None, onlyshow=None,
                       pmem='8GB', plot_max_samples:int=5000, **executor_args):
    """Produce rarefaction curves, i.e. reads/sample and alpha vs. depth plots.

    Parameters
    ----------
    counts : Pandas.DataFrame OR biom.table.Table
        The raw read counts. Columns are samples, rows are features.
    metrics : [str]
        List of alpha diversity metrics to use.
        Default is ["PD_whole_tree", "shannon", "observed_features"]
    num_steps : int
        Number of different rarefaction steps to test. The higher the slower.
        Default is 20.
    reference_tree : str
        Filepath to a newick tree file, which will be the phylogeny for unifrac
        alpha diversity distances. By default, qiime's GreenGenes tree is used.
    max_depth : int
        Maximal rarefaction depth. By default counts.sum().describe()['75%'] is
        used.
    min_depth : int
        Minimal rarefaction depth. By default: 1000.
    num_iterations : int
        Default: 10.
        Number of iterations to rarefy the input table.
    control_sample_names : {str}
        Default: [].
        A set of samples that serve as controls, i.e. samples that we are
        willing to loose during rarefaction. Only used for plotting.
    onlyshow : str
        Only return the single rarefaction graph with the given metric name.
        Default: None, i.e. return all graphs
    plot_max_samples : int
        Stop plotting rarefaction curves for individual samples, after
        plot_max_samples have been plotted to avoid overallocating memory / time.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    plt figure
    """
    assert isinstance(counts, pd.DataFrame) or isinstance(counts, Table)
    if isinstance(counts, pd.DataFrame):
        counts = counts.fillna(0.0)

    def pre_execute(workdir, args):
        # store counts as a biom file
        if isinstance(counts, pd.DataFrame):
            pandas2biom(workdir+'/input.biom', args['counts'])
        elif isinstance(counts, Table):
            with biom_open(workdir+'/input.biom', 'w') as f:
                counts.to_hdf5(f, "ggmap")
        # copy reference tree and correct missing branch lengths
        if len(set(args['metrics']) &
               set(['PD_whole_tree'])) > 0:
            if 'verbose' not in executor_args:
                verbose = sys.stderr
            else:
                verbose = executor_args['verbose']
            writeReferenceTree(args['reference_tree'], workdir,
                               fix_zero_len_branches, verbose=verbose,
                               name_analysis='rarefaction_curves')

        # prepare execution list
        sample_count_sums = None
        if isinstance(counts, pd.DataFrame):
            sample_count_sums = args['counts'].sum()
        elif isinstance(counts, Table):
            sample_count_sums = pd.Series(args['counts'].sum(axis='sample'))
        max_rare_depth = sample_count_sums.describe()['75%']
        if args['max_depth'] is not None:
            max_rare_depth = args['max_depth']
        if args['min_depth'] is None:
            # fall back to a default minimal rarefaction depth of 1000, if
            # min_depth argument is None
            args['min_depth'] = 1000
        f = open("%s/commands.txt" % workdir, "w")
        for depth in np.linspace(max(args['min_depth'], sample_count_sums.min()),
                                 max_rare_depth,
                                 args['num_steps'], endpoint=True):
            for iteration in range(args['num_iterations']):
                f.write("%i\t%s\n" % (
                    depth, iteration))
        f.close()

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        commands['pre'].append(
            ('qiime tools import '
             '--input-path %s '
             '--type "FeatureTable[Frequency]" '
             '--output-path %s') %
            (workdir+'/input.biom', workdir+'/input'))
        if args['reference_tree'] is not None:
            commands['pre'].append(
                ('qiime tools import '
                 '--input-path %s '
                 '--output-path %s '
                 '--type "Phylogeny[Rooted]"') %
                (workdir+'/reference.tree',
                 workdir+'/reference_tree.qza'))

        commands['main'] = [
            ('var_depth=`head -n ${%s} %s/commands.txt | '
             'tail -n 1 | cut -f 1`') % (settings.VARNAME_PBSARRAY, workdir),
            ('var_iteration=`head -n ${%s} %s/commands.txt | '
             'tail -n 1 | cut -f 2`') % (settings.VARNAME_PBSARRAY, workdir)]
        commands['main'].append((
            'qiime feature-table rarefy '
            '--i-table %s/input.qza '
            '--p-sampling-depth ${var_depth} '
            '--o-rarefied-table %s/rare_${var_depth}_${var_iteration} ') % (
            workdir, workdir))
        for metric in args['metrics']:
            plugin = 'alpha'
            treeinput = ''
            if metric == 'PD_whole_tree':
                plugin = 'alpha-phylogenetic'
                treeinput = '--i-phylogeny %s' % (
                    workdir+'/reference_tree.qza')
            commands['main'].append(
                ('qiime diversity %s '
                 '--i-table %s/rare_${var_depth}_${var_iteration}.qza '
                 '--p-metric %s '
                 ' %s '
                 '--o-alpha-diversity '
                 '%s/alpha_${var_depth}_${var_iteration}_%s') %
                (plugin, workdir,
                 _update_metric_alpha(metric),
                 treeinput, workdir, metric))
            commands['main'].append(
                ('qiime tools export '
                 '--input-path %s/alpha_${var_depth}_${var_iteration}_%s.qza '
                 '--output-path %s/alpharaw_${var_depth}_${var_iteration}_%s')
                % (workdir, metric, workdir, metric))

        return commands

    def post_execute(workdir, args):
        sample_ids = None
        sums = None
        if isinstance(args['counts'], pd.DataFrame):
            sample_ids = args['counts'].columns
            sums = args['counts'].sum()
        elif isinstance(args['counts'], Table):
            sample_ids = args['counts'].ids(axis='sample')
            sums = pd.Series(args['counts'].sum(axis='sample'), index=args['counts'].ids('sample'))

        results = {'metrics':
                   _parse_alpha_div_collated(workdir, sample_ids),
                   'readcounts': sums}
        return results

    def post_cache(cache_results):
        cache_results['results']['remaining'] = _getremaining(cache_results['results']['readcounts'], sample_grouping)
        cache_results['results'] = \
            _plot_rarefaction_curves(cache_results['results'],
                                     control_sample_names=control_sample_names,
                                     sample_grouping=sample_grouping,
                                     onlyshow=onlyshow,
                                     plot_max_samples=plot_max_samples,
                                     max_depth=max_depth)
        return cache_results


    return _executor('rare',
                     {'counts': counts,
                      'metrics': metrics,
                      'num_steps': num_steps,
                      'max_depth': max_depth,
                      'min_depth': min_depth,
                      'num_iterations': num_iterations,
                      'reference_tree': reference_tree},
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=settings.QIIME2_ENV,
                     ppn=1,
                     array=num_steps*num_iterations,
                     **executor_args)


def rarefy(counts, rarefaction_depth,
           ppn=1, **executor_args):
    """Rarefies a given OTU table to a given depth. This depth should be
       determined by looking at rarefaction curves.

    Paramaters
    ----------
    counts : Pandas.DataFrame OR biom.table.Table
        OTU counts
    rarefaction_depth : int
        Rarefaction depth that must be applied to counts.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    Pandas.DataFrame: Rarefied OTU table."""

    assert isinstance(counts, pd.DataFrame) or isinstance(counts, Table)
    if isinstance(counts, pd.DataFrame):
        counts = counts.fillna(0.0)

    def pre_execute(workdir, args):
        # store counts as a biom file
        if isinstance(counts, pd.DataFrame):
            pandas2biom(workdir+'/input.biom', args['counts'])
        elif isinstance(counts, Table):
            with biom_open(workdir+'/input.biom', 'w') as f:
                counts.to_hdf5(f, "ggmap")

    def commands(workdir, ppn, args):
        commands = []

        commands.append((
            'qiime tools import '
            '--input-path %s/input.biom '
            '--output-path %s/counts '
            '--type "FeatureTable[Frequency]"') % (workdir, workdir))
        commands.append((
            'qiime feature-table rarefy '
            '--i-table %s/counts.qza '
            '--p-sampling-depth %i '
            '--o-rarefied-table %s/rare ') % (
            workdir, args['rarefaction_depth'], workdir))
        commands.append(
            ('qiime tools export '
             '--input-path %s/rare.qza '
             '--output-path %s') %
            (workdir, workdir))

        return commands

    def post_execute(workdir, args):
        if isinstance(counts, pd.DataFrame):
            return biom2pandas(workdir+'/feature-table.biom')
        else:
            with biom_open(workdir+'/feature-table.biom', 'r') as f:
                return Table.from_hdf5(f)

    return _executor('rarefy',
                     {'counts': counts,
                      'rarefaction_depth': rarefaction_depth},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=ppn,
                     environment=settings.QIIME2_ENV,
                     **executor_args)
