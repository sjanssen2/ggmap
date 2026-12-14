import os
import sys
import shutil

import pandas as pd
from skbio.stats.distance import DistanceMatrix

from ggmap import settings
from ggmap.execute import _executor
from ggmap.snippets import sync_counts_metadata, pandas2biom
from ggmap.analyses._common import writeReferenceTree


def emperor(metadata, beta_diversities, fp_results, other_beta_diversities=None, infix="", run_tsne_umap=False, ppn=1, **executor_args):
    """Generates Emperor plots as qzv. Or procrustes if two distance metrics are given.

    Parameters
    ----------
    metadata : Pandas.DataFrame
        The metadata about samples to be plotted. Samples not included in
        metadata will be omitted from ordination and plotting!
    beta_diversities : dict(str: DistanceMatrix) OR dict(str: fp to qza)
        Dictionary of (multiple) beta diversity distance metrices.
        OR a dictionary of (multiple) QZA of beta diversity distance metrics,
        in case they are HUGE, i.e. multiple GB of filesize.
    fp_results : str
        Filepath to directory where to store generated emperor plot qzvs.
    other_beta_diversities : dict(str: DistanceMatrix)
        Default: None
        Dictionary of (multiple) beta diversity distance metrices as other
        distances for procrustes plots.
    infix : str
        Output filenames have pattern: "emperor%s_%s.gzv" % (infix, metric)
    run_tsne_umap : bool
        Default: False.
        Besides PCoA, also compute ordinations via t-SNE and UMAP.
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    ?"""

    ORDINATIONS = ['pcoa']
    if run_tsne_umap:
        ORDINATIONS.extend(['tsne', 'umap'])

    array = len(ORDINATIONS) * len(beta_diversities)

    def pre_execute(workdir, args):
        samples = set(args['metadata'].index)
        for metric in args['beta_diversities'].keys():
            if isinstance(args['beta_diversities'][metric], DistanceMatrix):
                samples &= set(args['beta_diversities'][metric].ids)
            else:
                if (not args['beta_diversities'][metric].endswith('.qza')) or (not os.path.exists(args['beta_diversities'][metric])):
                    raise ValueError("The file '%s' you provided as '%s' distance metric, does not end with .qza OR does not exists!" % (args['beta_diversities'][metric], metric))
        if args['other_beta_diversities'] is not None:
            if sorted(args['beta_diversities'].keys()) != sorted(args['other_beta_diversities'].keys()):
                raise ValueError("Procrustes: reference and other beta diversity metrics do NOT contain the same metrics!")
            for metric in args['other_beta_diversities'].keys():
                if isinstance(args['other_beta_diversities'][metric], DistanceMatrix):
                    samples &= set(args['other_beta_diversities'][metric].ids)
                else:
                    if (not args['other_beta_diversities'][metric].endswith('.qza')) or (not os.path.exists(args['other_beta_diversities'][metric])):
                        raise ValueError("The file '%s' you provided as other '%s' distance metric, does not end with .qza OR does not exists!" % (args['other_beta_diversities'][metric], metric))

        if isinstance(list(args['beta_diversities'].values())[0], DistanceMatrix):
            if (args['metadata'].shape[0] != len(samples)):
                sys.stderr.write(
                    'Info: reducing number of samples for Emperor plot to %i\n' %
                    len(samples))
        else:
            sys.stderr.write(
                'Info: since you provide file-paths to *.qza\'s, we cannot merge metadata and distance matrixes. Please ensure matching IDs yourself!')

        # write metadata to tmp file
        args['metadata'].loc[list(samples), :].to_csv(
            workdir+'/metadata.tsv', sep="\t", index_label='sample_name')

        # write distance metrices to tmp files
        for metric in args['beta_diversities'].keys():
            if isinstance(args['beta_diversities'][metric], DistanceMatrix):
                os.makedirs('%s/%s' % (workdir, metric), exist_ok=True)
                args['beta_diversities'][metric].filter(samples).write(
                    '%s/%s/distance-matrix.tsv' % (workdir, metric))
        if args['other_beta_diversities'] is not None:
            if isinstance(args['other_beta_diversities'][metric], DistanceMatrix):
                for metric in args['other_beta_diversities'].keys():
                    os.makedirs('%s/other_%s' % (workdir, metric), exist_ok=True)
                    args['other_beta_diversities'][metric].filter(samples).write(
                        '%s/other_%s/distance-matrix.tsv' % (workdir, metric))

    def commands(workdir, ppn, args):
        commands = {'pre': [], 'main': [], 'post': []}

        for metric in args['beta_diversities'].keys():
            # note: skip importing if user provides *.qza file-paths
            if isinstance(args['beta_diversities'][metric], DistanceMatrix):
                # import DistanceMatrix
                commands['pre'].append(
                    ('qiime tools import '
                     '--input-path %s/%s '
                     '--type "DistanceMatrix" '
                     '--output-path %s/beta_%s.qza ') %
                    (workdir, metric, workdir, metric))
            if args['other_beta_diversities'] is not None:
                if isinstance(args['other_beta_diversities'][metric], DistanceMatrix):
                    # import DistanceMatrix for other
                    commands['pre'].append(
                        ('qiime tools import '
                         '--input-path %s/other_%s '
                         '--type "DistanceMatrix" '
                         '--output-path %s/other_beta_%s.qza ') %
                        (workdir, metric, workdir, metric))

        arrayid = 1
        for metric in args['beta_diversities'].keys():
            for ordname in ORDINATIONS:
                # compute ordination
                commands['main'].append(
                    ('if [ ${%s} -eq %i ]; then qiime diversity %s '
                     '--i-distance-matrix %s '
                     '--o-%s %s/%s_%s; fi ') %
                    (settings.VARNAME_PBSARRAY, arrayid,
                     ordname,
                     '%s/beta_%s.qza' % (workdir, metric) if isinstance(args['beta_diversities'][metric], DistanceMatrix) else args['beta_diversities'][metric],
                     ordname, workdir, ordname, metric))

                # export ordination to return insights
                commands['main'].append(
                    ('if [ ${%s} -eq %i ]; then qiime tools export '
                     '--input-path %s/%s_%s.qza '
                     '--output-path %s/%s_%s; fi ') %
                     (settings.VARNAME_PBSARRAY, arrayid,
                      workdir, ordname, metric,
                      workdir, ordname, metric))

                if args['other_beta_diversities'] is not None:
                    # compute other ordination
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then qiime diversity %s '
                         '--i-distance-matrix %s '
                         '--o-%s %s/other_%s_%s; fi ') %
                        (settings.VARNAME_PBSARRAY, arrayid,
                         ordname,
                         '%s/other_beta_%s.qza' % (workdir, metric) if isinstance(args['other_beta_diversities'][metric], DistanceMatrix) else args['other_beta_diversities'][metric],
                         ordname, workdir, ordname, metric))

                    # generate procrustes emperor plot
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then qiime emperor procrustes-plot '
                         '--i-reference-pcoa %s/%s_%s.qza '
                         '--i-other-pcoa %s/other_%s_%s.qza '
                         '--m-metadata-file %s/metadata.tsv '
                         '--o-visualization %s/emperor-%s-procrustes_%s.qzv; fi') %
                        (settings.VARNAME_PBSARRAY, arrayid,
                         workdir, ordname, metric,
                         workdir, ordname, metric,
                         workdir,
                         workdir, ordname, metric))
                else:
                    # generate emperor plot
                    commands['main'].append(
                        ('if [ ${%s} -eq %i ]; then qiime emperor plot '
                         '--i-pcoa %s/%s_%s.qza '
                         '--m-metadata-file %s/metadata.tsv '
                         '--o-visualization %s/emperor-%s_%s.qzv; fi') %
                         (settings.VARNAME_PBSARRAY, arrayid,
                          workdir, ordname, metric,
                          workdir,
                          workdir, ordname, metric))
                arrayid += 1

        return commands

    def post_execute(workdir, args):
        results = {'ordinations': dict(), 'visualizations': dict()}
        os.makedirs(fp_results, exist_ok=True)
        label_procrustes = ""
        if args['other_beta_diversities'] is not None:
            label_procrustes = '-procrustes'
        for ordname in ORDINATIONS:
            for metric in args['beta_diversities']:
                with open("%s/%s_%s/ordination.txt" % (workdir, ordname, metric), 'r') as f:
                    results['ordinations'][metric] = f.readlines()
                results['visualizations'][metric] = os.path.join(
                    fp_results, 'emperor-%s%s%s_%s.qzv' % (ordname, label_procrustes, infix, metric))
                shutil.move(
                    "%s/emperor-%s%s_%s.qzv" % (workdir, ordname, label_procrustes, metric),
                    results['visualizations'][metric])
        return results

    return _executor('emperor',
                     {'metadata': metadata,
                      'beta_diversities': beta_diversities,
                      'other_beta_diversities': other_beta_diversities},
                     pre_execute,
                     commands,
                     post_execute,
                     environment=settings.QIIME2_ENV,
                     ppn=1,
                     array=array,
                     **executor_args)


def empress(metadata: pd.DataFrame, beta_diversities, counts: pd.DataFrame, reference_tree: str, fp_results: str, fix_zero_len_branches=False, infix="", ppn=1, **executor_args):
    """Empress Plot

    Parameters
    ----------
    metadata : Pandas.DataFrame
        The metadata about samples to be plotted. Samples not included in
        metadata will be omitted from ordination and plotting!
    counts : Pandas.DataFrame

    beta_diversities : dict(str: DistanceMatrix)
        Dictionary of (multiple) beta diversity distance metrices.
    reference_tree : str
        Filepath to insertion tree
    fp_results : str
        Filepath to directory where to store generated emperor plot qzvs.
    infix : str
        Output filenames have pattern: "emperor%s_%s.gzv" % (infix, metric)
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    ?"""
    # general sanity checks
    (counts, metadata) = sync_counts_metadata(counts, metadata)
    def pre_execute(workdir, args):
        samples = set(args['metadata'].index)
        for metric in args['beta_diversities'].keys():
            samples &= set(args['beta_diversities'][metric].ids)

        if (args['metadata'].shape[0] != len(samples)):
            sys.stderr.write(
                'Info: reducing number of samples for Emperor plot to %i\n' %
                len(samples))

        # write metadata to tmp file
        args['metadata'].loc[samples, :].to_csv(
            workdir+'/metadata.tsv', sep="\t", index_label='sample_name')

        # write distance metrices to tmp files
        for metric in args['beta_diversities'].keys():
            os.makedirs('%s/%s' % (workdir, metric), exist_ok=True)
            args['beta_diversities'][metric].filter(samples).write(
                '%s/%s/distance-matrix.tsv' % (workdir, metric))

        pandas2biom('%s/input.biom' % workdir, args['counts'])

        if 'verbose' not in executor_args:
            verbose = sys.stderr
        else:
            verbose = executor_args['verbose']
        writeReferenceTree(args['reference_tree'], workdir,
                           fix_zero_len_branches, verbose=verbose,
                           name_analysis='empress')

    def commands(workdir, ppn, args):
        commands = []

        commands.append((
            'qiime tools import '
            '--input-path %s/input.biom '
            '--output-path %s/counts '
            '--type "FeatureTable[Frequency]"') % (workdir, workdir))
        commands.append(
            ('qiime tools import '
             '--input-path %s '
             '--output-path %s '
             '--type "Phylogeny[Rooted]"') %
            (workdir+'/reference.tree',
             workdir+'/reference_tree.qza'))

        # import diversity matrix as qiime2 artifact
        for metric in args['beta_diversities'].keys():
            commands.append(
                ('qiime tools import '
                 '--input-path %s '
                 '--type "DistanceMatrix" '
                 # '--source-format DistanceMatrixDirectoryFormat '
                 '--output-path %s ') %
                ('%s/%s' % (workdir, metric),
                 # " % Properties([\"phylogenetic\"])"
                 # if 'unifrac' in metric else '',
                 '%s/beta_%s.qza' % (workdir, metric)))
            # compute PcoA
            commands.append(
                ('qiime diversity pcoa '
                 '--i-distance-matrix %s '
                 '--o-pcoa %s ') %
                ('%s/beta_%s.qza' % (workdir, metric),
                 '%s/pcoa_%s' % (workdir, metric))
            )
            # create empress plot
            commands.append(
                ('qiime empress community-plot '
                 '--i-tree %s '
                 '--i-feature-table %s '
                 '--i-pcoa %s '
                 '--m-sample-metadata-file %s '
                 '--o-visualization %s') %
                ('%s/reference_tree.qza' % workdir,
                 '%s/counts.qza' % workdir,
                 '%s/pcoa_%s.qza' % (workdir, metric),
                 '%s/metadata.tsv' % workdir,
                 '%s/empress_%s.qzv' % (workdir, metric),
                 )
            )

        return commands

    def post_execute(workdir, args):
        results = dict()
        os.makedirs(fp_results, exist_ok=True)
        for metric in args['beta_diversities']:
            results[metric] = os.path.join(
                fp_results, 'empress%s_%s.qzv' % (infix, metric))
            shutil.move(
                "%s/empress_%s.qzv" % (workdir, metric),
                results[metric])
        return results

    return _executor('empress',
                     {'metadata': metadata,
                      'counts': counts,
                      'reference_tree': reference_tree,
                      'beta_diversities': beta_diversities},
                     pre_execute,
                     commands,
                     post_execute,
                     environment="qiime2-2020.11",
                     ppn=ppn,
                     array=1,
                     **executor_args)
