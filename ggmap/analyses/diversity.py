import os
import sys
import shutil

import numpy as np
import pandas as pd
from biom.table import Table
from biom.util import biom_open
from skbio.tree import TreeNode
from skbio.stats.distance import DistanceMatrix

from ggmap import settings
from ggmap.execute import _executor
from ggmap.snippets import pandas2biom
from ggmap.analyses._common import writeReferenceTree


def _update_metric_alpha(metric):
    if metric == 'PD_whole_tree':
        return 'faith_pd'
    return metric


def alpha_diversity(counts, rarefaction_depth,
                    metrics=["PD_whole_tree", "shannon", "observed_features"],
                    num_iterations=10, reference_tree=None,
                    fix_zero_len_branches=False, ppn=1,
                    **executor_args):
    """Computes alpha diversity values for given BIOM table.

    Paramaters
    ----------
    counts : Pandas.DataFrame
        OTU counts
    rarefaction_depth : int
        Rarefaction depth that must be applied to counts.
    metrics : [str]
        Alpha diversity metrics to be computed.
    num_iterations : int
        Number of iterations to rarefy the input table.
    reference_tree : str OR skbio.TreeNode
        Reference tree file name for phylogenetic metics like unifrac.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    Pandas.DataFrame: alpha diversity values for each sample (rows) for every
    chosen metric (columns)."""

    if rarefaction_depth is None:
        num_iterations = 1

    def pre_execute(workdir, args):
        # store counts as a biom file
        pandas2biom(workdir+'/input.biom', args['counts'].fillna(0.0))
        os.mkdir(workdir+'/rarefaction/')
        os.mkdir(workdir+'/alpha/')
        os.mkdir(workdir+'/alpha_plain/')
        # copy reference tree and correct missing branch lengths
        if len(set(args['metrics']) &
               set(['PD_whole_tree'])) > 0:
            if 'verbose' not in executor_args:
                verbose = sys.stderr
            else:
                verbose = executor_args['verbose']
            if isinstance(args['reference_tree'], TreeNode):
                if fix_zero_len_branches:
                    raise ValueError("You provided a skbio.TreeNode NOT a filepath to a newick file. I cannot fix zero branch length issues four you!")
                args['reference_tree'].write(workdir+'/reference.tree')
            else:
                writeReferenceTree(args['reference_tree'], workdir,
                                   fix_zero_len_branches, verbose=verbose,
                                   name_analysis='alpha_diversity')

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        commands['pre'].append(
            ('qiime tools import '
             '--input-path %s '
             '--type "FeatureTable[Frequency]" '
             # '--source-format BIOMV210Format '
             '--output-path %s ') %
            (workdir+'/input.biom', workdir+'/input'))
        if 'PD_whole_tree' in args['metrics']:
            commands['pre'].append(
                ('qiime tools import '
                 '--input-path %s '
                 '--output-path %s '
                 '--type "Phylogeny[Rooted]"') %
                (workdir+'/reference.tree',
                 workdir+'/reference_tree.qza'))

        file_raretable = workdir+'/rarefaction/rare_%s_${%s}.qza' % (
            args['rarefaction_depth'], settings.VARNAME_PBSARRAY)
        if args['rarefaction_depth'] is not None:
            commands['main'].append(
                ('qiime feature-table rarefy '
                 '--i-table %s '
                 '--p-sampling-depth %i '
                 '--o-rarefied-table %s') %
                (workdir+'/input.qza', args['rarefaction_depth'],
                 file_raretable)
            )
        else:
            commands['main'].append('cp %s %s' % (
                workdir+'/input.qza',
                workdir+'/rarefaction/rare_%s_${%s}.qza' % (
                    rarefaction_depth, settings.VARNAME_PBSARRAY)))
        for metric in args['metrics']:
            file_alpha = workdir+'/alpha/alpha_%s_${%s}_%s.qza' % (
                args['rarefaction_depth'], settings.VARNAME_PBSARRAY, metric)
            plugin = 'alpha'
            treeinput = ''
            if metric == 'PD_whole_tree':
                plugin = 'alpha-phylogenetic'
                treeinput = '--i-phylogeny %s' % (
                    workdir+'/reference_tree.qza')
            commands['main'].append(
                ('qiime diversity %s '
                 '--i-table %s '
                 '--p-metric %s '
                 ' %s '
                 '--o-alpha-diversity %s') %
                (plugin, file_raretable,
                 _update_metric_alpha(metric),
                 treeinput,
                 file_alpha))
            commands['main'].append(
                ('qiime tools export '
                 '--input-path %s/alpha/alpha_%s_${%s}_%s.qza '
                 '--output-path %s/alpha_plain/%s/${%s}/%s') %
                (workdir, args['rarefaction_depth'], settings.VARNAME_PBSARRAY, metric,
                 workdir, args['rarefaction_depth'], settings.VARNAME_PBSARRAY, metric))

        return commands

    def post_execute(workdir, args):
        dir_plain = '%s/alpha_plain/%s/' % (workdir, args['rarefaction_depth'])
        results_alpha = dict()
        for iteration in next(os.walk(dir_plain))[1]:
            for metric in next(os.walk(dir_plain + '/' + iteration))[1]:
                if metric not in results_alpha:
                    results_alpha[metric] = []
                file_alpha = '%s/%s/%s/alpha-diversity.tsv' % (
                    dir_plain, iteration, metric)
                alpha_results = pd.read_csv(file_alpha, sep="\t", dtype=str)
                alpha_results = alpha_results.set_index(alpha_results.columns[0])
                alpha_results = alpha_results.astype(float)
                results_alpha[metric].append(alpha_results)

        for metric in results_alpha.keys():
            results_alpha[metric] = pd.concat(
                results_alpha[metric], axis=1).mean(axis=1)
            results_alpha[metric].name = metric
        result = pd.concat(results_alpha.values(), axis=1)
        result.index.name = 'iter%s_depth%s' % (
            args['num_iterations'], args['rarefaction_depth'])
        return result

    return _executor('adiv',
                     {'counts': counts.fillna(0.0),
                      'metrics': metrics,
                      'rarefaction_depth': rarefaction_depth,
                      'num_iterations': num_iterations,
                      'reference_tree': reference_tree},
                     pre_execute,
                     commands,
                     post_execute,
                     environment=settings.QIIME2_ENV,
                     ppn=ppn,
                     array=num_iterations,
                     **executor_args)


def beta_diversity(counts,
                   metrics=["unweighted_unifrac",
                            "weighted_unifrac",
                            "bray_curtis"],
                   reference_tree=None,
                   fix_zero_len_branches=False,
                   remove_zero_entropy_samples: bool=False,
                   use_sklearn_parallel: bool=False,
                   **executor_args):
    """Computes beta diversity values for given BIOM table.

    Parameters
    ----------
    counts : Pandas.DataFrame OR biom.table.Table
        OTU counts
    metrics : [str]
        Beta diversity metrics to be computed.
    reference_tree : str OR skbio.TreeNode
        Reference tree file name for phylogenetic metics like unifrac.
    use_sklearn_parallel : bool
        For huge feature-tables, you might want to replace the Qiime2 distance
        computation with a more hacky one based on scikit-learn, see
        https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances.html
        To also use parallel computation of non-phylogenetic metrics.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    Dict of Pandas.DataFrame, one per metric."""
    def _update_metric_beta(metric):
        if metric == 'bray_curtis':
            return 'braycurtis'
        elif metric == 'weighted_unifrac':
            return 'weighted_normalized_unifrac'
        return metric

    assert isinstance(counts, pd.DataFrame) or isinstance(counts, Table)
    if isinstance(counts, pd.DataFrame):
        counts = counts.fillna(0.0)

    zeroEntropySamples = []
    lst_samplenames = []
    if isinstance(counts, pd.DataFrame):
        lst_samplenames = counts.columns
    elif isinstance(counts, Table):
        lst_samplenames = counts.ids('sample')
    for sample in lst_samplenames:
        if isinstance(counts, pd.DataFrame):
            if counts[sample].value_counts().shape[0] <= 1:
                zeroEntropySamples.append(sample)
        elif isinstance(counts, Table):
            if len(np.unique(counts.data(sample, axis='sample'))) <= 1:
                zeroEntropySamples.append(sample)
    if remove_zero_entropy_samples is False:
        if len(zeroEntropySamples) > 0:
            raise ValueError("%i samples have zero entropy, i.e. all features have the same value, which can lead to downstream errors and is quite unlikely to happen for real data. Please check and remove those samples:\n%s\nOr set 'remove_zero_entropy_samples=True'." % (len(zeroEntropySamples), ', '.join(map(lambda x: '"%s"' % x, zeroEntropySamples))))
    else:
        if isinstance(counts, pd.DataFrame):
            counts = counts.loc[:, [s for s in counts.columns if s not in zeroEntropySamples]]
        else:
            counts = counts.filter([s for s in counts.ids('sample') if s not in zeroEntropySamples], axis='sample')
        if 'verbose' not in executor_args:
            verbose = sys.stderr
        else:
            verbose = executor_args['verbose']
        if len(zeroEntropySamples) > 0:
            verbose.write('Silently excluded %i samples, due to their zero entropy.\n' % len(zeroEntropySamples))
    if counts.shape[1] <= 1:
        raise ValueError("Your feature table has less than two samples!")

    for sample in lst_samplenames:
        if ',' in sample:
            raise ValueError("You sample names contain ',' character. This will hurt skbio. You need to remove/replace ','!")

    def pre_execute(workdir, args):
        # store counts as a biom file
        if isinstance(args['counts'], pd.DataFrame):
            pandas2biom(workdir+'/input.biom', args['counts'])
        elif isinstance(args['counts'], Table):
            with biom_open(workdir+'/input.biom', 'w') as f:
                args['counts'].to_hdf5(f, "ggmap")

        os.mkdir(workdir+'/beta_qza')
        # copy reference tree and correct missing branch lengths
        if len(set(args['metrics']) &
               set(['unweighted_unifrac', 'weighted_unifrac'])) > 0:
            if 'verbose' not in executor_args:
                verbose = sys.stderr
            else:
                verbose = executor_args['verbose']
            if isinstance(args['reference_tree'], TreeNode):
                if fix_zero_len_branches:
                    raise ValueError("You provided a skbio.TreeNode NOT a filepath to a newick file. I cannot fix zero branch length issues four you!")
                args['reference_tree'].write(workdir+'/reference.tree')
            else:
                writeReferenceTree(args['reference_tree'], workdir,
                                   fix_zero_len_branches, verbose=verbose,
                                   name_analysis='beta_diversity')

        if use_sklearn_parallel:
            # copy the necessary helper python script into the working directory
            # to make sure it can be called with the correct file path
            shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../scripts/beta_parallel.py')),
                        '%s' % workdir)

    def commands(workdir, ppn, args):
        metrics_phylo = []
        metrics_nonphylo = []
        for metric in map(_update_metric_beta, args['metrics']):
            if metric.endswith('_unifrac'):
                metrics_phylo.append(metric)
            else:
                metrics_nonphylo.append(metric)

        commands = {'pre': [], 'main': [], 'post': []}
        # import biom table into q2 fragment
        # commands.append('mkdir -p %s' % (workdir+'/beta_qza'))
        if (not use_sklearn_parallel) or (len(metrics_phylo) > 0):
            commands['pre'].append(
                ('qiime tools import '
                 '--input-path %s '
                 '--type "FeatureTable[Frequency]" '
                 '--output-path %s ') %
                (workdir+'/input.biom', workdir+'/input'))
        if len(metrics_phylo) > 0:
            commands['pre'].append(
                ('qiime tools import '
                 '--input-path %s '
                 '--output-path %s '
                 '--type "Phylogeny[Rooted]"') %
                (workdir+'/reference.tree',
                 workdir+'/reference_tree.qza'))
        for i, metric in enumerate(metrics_nonphylo + metrics_phylo):
            if metric in metrics_nonphylo:
                if use_sklearn_parallel:
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then '
                         'python %s/beta_parallel.py '
                         '%s/input.biom '
                         '%s/beta_qza/%s.qza '
                         '%s %s; '
                         'fi') % (
                         settings.VARNAME_PBSARRAY, i+1,
                         workdir,
                         workdir,
                         workdir, metric,
                         metric,
                         ppn))
                else:
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then qiime diversity beta '
                         '--i-table %s '
                         '--p-metric %s '
                         '--p-n-jobs %i '
                         '--o-distance-matrix %s%s; fi') %
                        (settings.VARNAME_PBSARRAY, i+1,
                         workdir+'/input.qza', metric, ppn,
                         workdir+'/beta_qza/', metric))
            elif metric in metrics_phylo:
                commands['main'].append(
                    ('if [ ${%s} -eq %i ]; then qiime diversity beta-phylogenetic '
                     '--i-table %s '
                     '--i-phylogeny %s '
                     '--p-metric %s '
                     '--p-threads %i '
                     '--o-distance-matrix %s%s; fi') %
                    (settings.VARNAME_PBSARRAY, i+1,
                     workdir+'/input.qza', workdir+'/reference_tree.qza',
                     metric,
                     # bug in q2 plugin: crashs 'if the number of threads requested
                     # exceeds the approximately n / 2 samples, then an exception
                     # is raised'
                     min(ppn, int(args['counts'].shape[1] / 2.2)),
                     workdir+'/beta_qza/', metric))
            commands['main'].append(
                ('if [ ${%s} -eq %i ]; then qiime tools export '
                 '--input-path %s/beta_qza/%s.qza '
                 '--output-path %s/beta/%s/; fi') %
                (settings.VARNAME_PBSARRAY, i+1, workdir, metric, workdir, metric))
        return commands

    def post_execute(workdir, args):
        results = dict()
        for metric in args['metrics']:
            results[metric] = DistanceMatrix.read(
                '%s/beta/%s/distance-matrix.tsv' % (
                    workdir,
                    _update_metric_beta(metric)))
        return results

    return _executor('bdiv',
                     {'counts': counts,
                      'metrics': metrics,
                      'reference_tree': reference_tree},
                     pre_execute,
                     commands,
                     post_execute,
                     array=len(metrics),
                     environment=settings.QIIME2_ENV,
                     **executor_args)
