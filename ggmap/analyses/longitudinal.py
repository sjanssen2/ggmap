import os
import sys
import shutil
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from skbio import OrdinationResults
from skbio.tree import TreeNode
from skbio.stats.distance import DistanceMatrix

from ggmap import settings
from ggmap.execute import _executor, get_conda_activate_cmd
from ggmap.snippets import sync_counts_metadata, check_column_presents


def volatility(metadata: pd.DataFrame, alpha_diversity: pd.DataFrame,
               col_entity: str, col_group: str, col_event: str,
               col_alpha_metric: str='shannon', **executor_args):
    """"""
    def pre_execute(workdir, args):
        # store alpha diversity as tsv file
        alpha_diversity.to_csv(
            workdir+'/diversity.tsv', sep="\t", index_label='sample_name')
        # store metadata as tsv file
        metadata.to_csv(
            workdir+'/metadata.tsv', sep="\t", index_label='sample_name')

    def commands(workdir, ppn, args):
        commands = []

        commands.append(
            ('qiime longitudinal volatility '
             '--m-metadata-file %s '
             '--m-metadata-file %s '
             '--p-default-metric %s '
             '--p-default-group-column %s '
             '--p-state-column %s '
             '--p-individual-id-column %s '
             '--o-visualization %s/volatility.qzv ') %
            (workdir+'/metadata.tsv',
             workdir+'/diversity.tsv',
             col_alpha_metric,
             col_group,
             col_event,
             col_entity,
             workdir))
        commands.append(
             ('qiime tools export '
              '--input-path %s/volatility.qza '
              '--output-path %s') %
             (workdir, workdir))
        return commands

    def post_execute(workdir, args):
        # taxonomy = pd.read_csv('%s/taxonomy.tsv' % workdir, sep="\t",
        #                        index_col=0)
        # return taxonomy
        return None

    # if fp_classifier is not None:
    #     fp_classifier = os.path.abspath(fp_classifier)
    return _executor('volatility',
                     {'metadata': metadata,
                      'alpha_diversity': alpha_diversity},
                     pre_execute,
                     commands,
                     post_execute,
                     environment=settings.QIIME2_ENV,
                     ppn=1,
                     **executor_args)


def metalonda(counts: pd.DataFrame, meta: pd.DataFrame, col_time: str, col_entities: str, col_phenotype: str,
              colors_phenotype: dict={}, taxonomy: pd.Series=None,
              num_intervals: int=20, num_permutations: int=100,
              rf_iterations: int=10, rf_train_test_ratio: float=0.5,
              ppn=12, pmem='10GB', walltime='2:00:00', **executor_args):
    """METAgenomic LONgitudinal Differential Abundance method.

    Paramaters
    ----------
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose, dirty

    Returns
    -------
    ?

    Install
    -------
    conda create -n MetaLonDA r-essentials r-base
    conda activate MetaLonDA
    conda install -c r -c conda-forge r-git2r r-httr r-gh r-usethis

    # you should not update to later version if R asks for, because this will crash condas R packages
    R
    	install.packages("devtools")
    	library("devtools")
    	if (!requireNamespace("BiocManager", quietly = TRUE))
    		install.packages("BiocManager")
    	BiocManager::install("DESeq2")
    	BiocManager::install("metagenomeSeq")
    	BiocManager::install("edgeR")
    	install.packages("MetaLonDA")
    """
    counts = counts.loc[:, set(counts.columns) & set(meta.index)]
    meta = meta.loc[set(counts.columns) & set(meta.index), :]

    # since MetaLonDA uses feature names for file names,
    # we need to rename those in order to prevent file system issues
    # e.g. if feature names are full length 16S sequences
    map_featurenames = pd.Series({feature: "feature%i" % (i+1) for (i, feature) in enumerate(counts.sort_index().index)})
    counts_orig = counts.copy()
    counts.index = map_featurenames.loc[counts.index]

    def pre_execute(workdir, args):
        if meta[args['col_phenotype']].unique().shape[0] != 2:
            raise ValueError("You have more / less than 2 phenotypes!")

        # test if demux table contains necessary columns
        missing_columns = []
        for c in [col_time, col_entities, col_phenotype]:
            if c not in args['meta'].columns:
                missing_columns.append(c)
        if len(missing_columns) > 0:
            raise ValueError("You metadata do not contain all specified columns. I am missing column(s) '%s'!" % "', '".join(missing_columns))

        args['counts'].to_csv('%s/counts.csv' % workdir, sep="\t")
        map_featurenames.to_csv('%s/map_featurenames.csv' % workdir, sep="\t", header=True)

        # generate R code
        with open('%s/metalonda.R' % workdir, 'w') as f:
            f.write('library(MetaLonDA); packageVersion("MetaLonDA")\n')
            f.write('counts <- as.matrix(read.csv("%s/counts.csv", sep="\\t", row.names=1, header=T))\n' % workdir)
            f.write('Group = factor(c(%s))\n' % ', '.join(map(lambda x: '"%s"' % x, args['meta'].loc[args['counts'].columns, args['col_phenotype']].values)))
            f.write('Time = c(%s)\n' % ', '.join(map(lambda x: '%s' % x, args['meta'].loc[args['counts'].columns, args['col_time']].values)))
            f.write('ID = factor(c(%s))\n' % ', '.join(map(lambda x: '"%s"' % x, args['meta'].loc[args['counts'].columns, args['col_entities']].values)))

            f.write(('output.metalonda.all = metalondaAll('
                        'Count = counts, '
                        'Time = Time, '
                        'Group = Group, '
                        'ID = ID, '
                        'n.perm = %i, '
                        'fit.method = "nbinomial", '
                        'num.intervals = %i, '
                        'parall = FALSE, '
                        'pvalue.threshold = 0.05, '
                        'adjust.method = "BH", '
                        'time.unit = "days", '
                        'norm.method = "none", '
                        'prefix = "%s/MetaLonDA_results", '
                        'ylabel = "Read Counts", '
                        'col = c("black", "green"))\n') % (args['num_permutations'], args['num_intervals'], workdir))

    def commands(workdir, ppn, args):
        commands = []

        commands.append('export TMPDIR=%s' % workdir)
        commands.append('R --vanilla < %s/metalonda.R' % workdir)

        return commands

    def post_execute(workdir, args):
        if 'verbose' not in executor_args:
            verbose = sys.stderr
        else:
            verbose = executor_args['verbose']

        # parse dominant intervals and re-map feature names
        intervalls = pd.read_csv('%s/MetaLonDA_results/MetaLonDA_TimeIntervals.csv' % workdir, sep=",", index_col=0)
        map_featurenames = pd.read_csv('%s/map_featurenames.csv' % workdir, sep="\t").rename(columns={'Unnamed: 0': 'feature', '0': 'mapped_name'}).set_index('mapped_name')
        intervalls.index = map_featurenames.loc[intervalls.index, 'feature']
        intervalls = intervalls.reset_index().set_index(['feature', 'start', 'end'])

        featurecounts = []
        counts_remapped = counts.copy()
        counts_remapped.index = map_featurenames.loc[counts_remapped.index, 'feature']
        for (feature, start, end), row in intervalls.iterrows():
            x = meta[[col_entities, col_time]].merge(counts_remapped.loc[feature, :], left_index=True, right_index=True)
            x = x[x[col_time].apply(lambda x: start <= x <= end)].groupby(col_entities)[feature].mean()
            x.name = '%s@%s@%s' % (feature, start, end)
            featurecounts.append(x)
        featurecounts = pd.concat(featurecounts, axis=1, sort=False).T.reindex(meta[args['col_entities']].unique(), axis=1).fillna(0)

        phenotypes = meta.groupby(args['col_entities'])[args['col_phenotype']].unique().apply(lambda x: x[0])

        if (rf_iterations > 0) and (verbose is not None):
            verbose.write("running random forest: ")
        rf_scores = []
        for i in range(rf_iterations):
            if verbose is not None:
                verbose.write(".")
            # 50% train, 50% test
            clf = RandomForestClassifier(n_estimators=1000, n_jobs=1)
            X_train, X_test, y_train, y_test = train_test_split(
                featurecounts.T,
                phenotypes,
                test_size=rf_train_test_ratio)

            # train the ML tool
            clf = clf.fit(X_train, y_train)
            # make predictions for test samples
            prediction = pd.Series(clf.predict(X_test), index=X_test.index)
            # assess accurracy
            rf_scores.append({'accurracy': clf.score(X_test, y_test), 'iteration': i+1})
        if (rf_iterations > 0) and (verbose is not None):
            verbose.write(" done.\n")

        return {'intervals': intervalls,
                'featurecounts': featurecounts,
                'phenotypes': phenotypes,
                'rf_scores': pd.DataFrame(rf_scores)
               }

    def post_cache(cache_results):
        intervals = cache_results['results']['intervals'].reset_index()

        for phenotype in meta[col_phenotype].unique():
            if phenotype not in colors_phenotype:
                colors_phenotype[phenotype] = (['green', 'blue']*4)[len(colors_phenotype)]
        fig, ax = plt.subplots(1,1, figsize=(10, 0.5*intervals['feature'].unique().shape[0]))
        feature_names = dict()
        for i, (feature, g) in enumerate(intervals.groupby('feature')):
            feature_names[feature] = {
                'name': '%i: %s...' % (len(feature_names), feature[:40]) if len(feature) > 40 else feature,
                'taxonomy': "" if taxonomy is None else [r for r in taxonomy[feature].split(';') if len(r.strip()[3:]) > 0][-1],
            }
            for j, (phenotype, g_pheno) in enumerate(g.groupby('dominant')):
                for _, row in g_pheno.sort_values('start').iterrows():
                    ax.hlines(i, row['start'], row['end'], lw=6, color=colors_phenotype[phenotype])
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels([f['name'] for f in feature_names.values()])
        ax.set_ylim(-1, len(feature_names))
        ax.xaxis.grid(which='both')
        ax.yaxis.grid(which='both')
        if taxonomy is not None:
            ax_taxa = ax.twinx()
            ax_taxa.set_ylim(ax.get_ylim())
            ax_taxa.set_yticks(ax.get_yticks())
            ax_taxa.set_yticklabels([f['taxonomy'] for f in feature_names.values()])

        ax.set_xlabel(col_time)
        ax.set_title("MetaLonDA significant intervals, %i permutations and %i time intervals" % (num_permutations, num_intervals))
        ax.legend(
            handles=[mpatches.Patch(color=colors_phenotype[phenotype], label=phenotype) for phenotype in meta[col_phenotype].unique()],
            loc='upper left',
            bbox_to_anchor=(1.21, 1.05), title="dominant in:")
        cache_results['results']['plot_summary'] = ax

        fig, axes = plt.subplots(intervals['feature'].unique().shape[0], 1, figsize=(10, 5*intervals['feature'].unique().shape[0]), sharex=False, sharey=False)
        for i, (feat, _) in enumerate(intervals.groupby('feature')):
            data = meta[[col_entities, col_time, col_phenotype]].merge(counts_orig.loc[feat,:], left_index=True, right_index=True)
            sns.lineplot(data=data, y=feat, x=col_time, hue=col_phenotype, palette=colors_phenotype, estimator=None, units=col_entities, ax=axes[i])
            axes[i].set_title(feature_names[feat]['name'])
            if taxonomy is not None:
                axes[i].set_title(axes[i].get_title() + "\n" + feature_names[feat]['taxonomy'])
            axes[i].set_ylabel('reads')
            axes[i].xaxis.grid(which='both')
        cache_results['results']['plot_counts'] = ax

        return cache_results


    return _executor('metalonda',
                     {'counts': counts.fillna(0.0),
                      'meta': meta,
                      'col_time': col_time,
                      'col_entities': col_entities,
                      'col_phenotype': col_phenotype,
                      'num_intervals': num_intervals,
                      'num_permutations': num_permutations},
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache=post_cache,
                     ppn=ppn,
                     pmem=pmem,
                     walltime=walltime,
                     environment="ggmap_metalonda",
                     **executor_args)



def pldist(counts: pd.DataFrame, meta: pd.DataFrame, reference_tree: TreeNode, col_time: str, col_entities: str, ppn=1, pmem='5GB', **executor_args):
    """Paired and Longitudinal Ecological Dissimilarities.

    Paramaters
    ----------
    counts: pd.DataFrame
        feature-table
    meta: pd.DataFrame
        metadata
    reference_tree: skbio.TreeNode
        Insertion tree containing all feature-ids as tips
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose, dirty

    Returns
    -------
    {beta: dict(metric: skbio.DistanceMatrix),
     meta_entities: pd.DataFrame}
    """
    counts, meta = sync_counts_metadata(counts, meta)
    check_column_presents(meta, [col_time, col_entities])
    GAMMAS = ["0", "0.5", "1"]

    def pre_execute(workdir, args):
        # write sample metadata
        idx_name = 'level_0'
        if args['meta'].index.name is not None:
            idx_name = args['meta'].index.name
        meta_samples = args['meta'].reset_index().rename(columns={args['col_entities']: 'subjID', args['col_time']: 'time', idx_name: 'sampID'})[["subjID", "sampID", "time"]].sort_values('sampID')
        meta_samples.to_csv('%s/meta_samples.tsv' % workdir, sep="\t", index_label='sample')

        # write feature counts
        nonzero_counts = args['counts'][args['counts'].sum(axis=1) > 0]
        nonzero_counts.T.loc[meta_samples['sampID'].values, :].to_csv('%s/counts.tsv' % workdir, sep="\t", index_label='otu')

        # write tree
        tree = args['reference_tree'].shear(list(nonzero_counts.index))
        tree.prune()
        tree.write('%s/tree.newick' % workdir)

        # generate R code
        with open('%s/pldist.R' % workdir, 'w') as f:
            f.write('library(pldist)\n')
            f.write('library(ape)\n')
            f.write('ggmap.otus <- as.matrix(read.table("%s/counts.tsv", header=TRUE, sep = "\\t", row.names = 1, as.is=TRUE))\n' % workdir)
            f.write('ggmap.meta <- read.table("%s/meta_samples.tsv", header=TRUE, sep = "\\t", row.names = 1)\n' % workdir)
            f.write('ggmap.tree <- read.tree(file="%s/tree.newick")\n' % workdir)
            for clr in ['TRUE', 'FALSE']:
                f.write('res <- pldist(ggmap.otus, ggmap.meta, paired=FALSE, binary=FALSE, method="unifrac", tree=ggmap.tree, gam=c(%s), clr=%s)\n' % (','.join(GAMMAS), clr))
                for gamma in GAMMAS+['UW']:
                    f.write('write.table(res$D[,,"d_%s"], "%s/res_%sCLR_%s.tsv", sep="\t", row.names=TRUE, col.names=NA)\n' % (gamma, workdir, 'no' if clr == 'FALSE' else '', gamma))

    def commands(workdir, ppn, args):
        commands = []

        commands.append('R --vanilla < %s/pldist.R' % workdir)

        return commands

    def post_execute(workdir, args):
        # identify metadata columns that apply to host_subjects not to individual samples
        entity_unique_cols = None
        for entity, g in args['meta'].groupby(args['col_entities']):
            nunique = g.apply(pd.Series.nunique)
            if entity_unique_cols is None:
                entity_unique_cols = set(nunique[nunique == 1].index)
            else:
                entity_unique_cols &= set(nunique[nunique == 1].index)
        # exclude columns that are identical across all host_subjects
        entity_unique_cols -= {col for col, n in args['meta'].apply(pd.Series.nunique).iteritems() if n == 1}
        meta_entities = args['meta'][list(entity_unique_cols)].groupby(args['col_entities']).apply(lambda row: row.iloc[0])

        # load results
        pldist_dms = dict()
        for clr in ['TRUE', 'FALSE']:
            for gamma in GAMMAS+['UW']:
                name = ('noCLR' if clr == 'FALSE' else 'CLR') + '_' + gamma
                pldist_dms[name] = pd.read_csv('%s/res_%sCLR_%s.tsv' % (workdir, 'no' if clr == 'FALSE' else '', gamma), sep="\t", index_col=0)
                pldist_dms[name] = DistanceMatrix(pldist_dms[name], ids=pldist_dms[name].index)

        return {'beta': pldist_dms, 'meta_entities': meta_entities}

    return _executor('pldist',
                     {'counts': counts.fillna(0.0),
                      'meta': meta,
                      'reference_tree': reference_tree,
                      'col_time': col_time,
                      'col_entities': col_entities},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=ppn,
                     pmem=pmem,
                     walltime="00:59:00",
                     environment=settings.PLDIST_ENV,
                     **executor_args)



def tempted(counts: pd.DataFrame, sample_metadata: pd.DataFrame,
            pivot_samples: pd.Series, fp_results: str, infix: str="",
            col_subject: str='host_subject_id', col_collection_date: str='collection_timestamp',
            drop_samples_lessThanCounts: int=1, drop_feature_lessInRatioSamples: float=0.05, drop_subjects_lessTimepoints: int=2,
            apply_clr: bool=True, apply_svd: bool=True,
            components: int=5,
            environment=settings.QIIME2_ENV,
            ppn=1, pmem='4GB', **executor_args):
    """Run tempted analysis and return Emperor plots.

    Parameters
    ----------
    counts : pd.DataFrame
        Feature in rows x Samples in columns read counts.
    sample_metadata : pd.DataFrame
        Metadata about samples (not about subjects, i.e. multiple samples have the same subject)
    pivot_samples: pd.Series
        A pd.Series that holds one sample_name per subject to point to the sample/timepoint that shall form the baseline, i.e. time point zero.
        Used to compute the delta between each timepoint and this sample.
    fp_results: str
        Filepath for generated Emperor plot.
    infix: str
        Infix for emperor file name.
    col_subject: str
        the column name in the metadata that gives the subject name, i.e. used as grouper for multiple timepoints per subject
    col_collection_date: str
        the column name in the metadata that holds an actual date of sample collections. These dates will be used to compute time deltas.
    drop_samples_lessThanCounts: int
        Samples with less than this number of feature counts in total will be dropped.
    drop_feature_lessInRatioSamples: float
        Features that occure in less than this percentage of samples will be dropped.
    drop_subjects_lessTimepoints: int
        Subjects with less than this number of samples/timepoints will be dropped.
    apply_clr: bool
        Transform feature counts?
    apply_svd: bool
        Centralize feature counts?
    components: int
        Number of components for tempted computation = PC axes?!
    """
    meta = sample_metadata.copy()
    counts_internal = counts.copy()

    COL = 'COLTEMPTED'
    if COL in meta.columns:
        raise ValueError("Column named %s already found in your sample_metadata!" % COL)

    # general sanity checks
    check_column_presents(meta, [col_subject, col_collection_date])
    #(counts, sample_metadata) = sync_counts_metadata(counts, sample_metadata.dropna(subset=[col_subject, col_collection_date]))
    if len(set(pivot_samples.values) - set(meta.index)):
        raise ValueError("Not all samples in your pivot_samples are included in sample_metadata (after syncing with counts)! Missing samples are:\n  - %s" % '\n  - '.join(sorted(list(set(pivot_samples.values) - set(meta.index)))))

    if 'verbose' in executor_args and executor_args['verbose'] is not None:
        executor_args['verbose'].write('You start tempted with    %i subjects, %i samples and %i features.\n' % (len(meta[col_subject].unique()), counts.shape[1], counts.shape[0]))

    # filter out samples with less than drop_samples_lessThanCounts reads
    counts_internal = counts_internal.T[counts_internal.sum() >= drop_samples_lessThanCounts].T

    # filter ASVs not occuring in at least drop_feature_lessInRatioSamples% of all samples
    asvs = [asv for asv, numsamples in (counts_internal > 0).sum(axis=1).items() if numsamples >= counts_internal.shape[1] * drop_feature_lessInRatioSamples]
    counts_internal = counts_internal.loc[asvs, :]

    # compute actual time deltas per subject
    for subject, g in meta.groupby(col_subject):
        idx_baseline = pivot_samples.loc[subject]
        if isinstance(idx_baseline, pd.Series):
            # multiple samples point to the baseline!!
            # check if both samples point to the very same date
            dates = meta.loc[idx_baseline.values, col_collection_date].unique()
            if len(dates) != 1:
                raise ValueError("Your pivot_samples hold multiple samples for subject %s with different dates!!\n%s" % (subject, dates))
            idx_baseline = idx_baseline.iloc[0]
        try:
            # time might be given as date or as float, try date first ...
            _baseline = pd.to_datetime(str(meta.loc[idx_baseline, col_collection_date]))
        except ValueError as e:
            # ... resort to float later
            _baseline = float(meta.loc[idx_baseline, col_collection_date])

        x = None
        try:
            # time might be given as date or as float, try date first ...
            times = g[col_collection_date].apply(lambda x: pd.to_datetime(str(x)))
            x = (times - _baseline).dt.days.apply(float)
        except ValueError as e:
            # ... resort to float later
            x = g[col_collection_date].apply(float) - _baseline
        meta.loc[x.index, COL] = x.loc[x.index]

    # filter out subjects with less than drop_subjects_lessTimepoints samples
    (counts_internal, meta) = sync_counts_metadata(counts_internal, meta.dropna(subset=[col_subject, col_collection_date]), verbose=None)
    subjects = [hsid for (hsid, num_samples) in meta.groupby(col_subject).size().items() if num_samples >= drop_subjects_lessTimepoints]
    meta = meta[meta[col_subject].isin(subjects)]
    (counts_internal, meta) = sync_counts_metadata(counts_internal, meta.dropna(subset=[col_subject, col_collection_date]), verbose=None)

    if 'verbose' in executor_args and executor_args['verbose'] is not None:
        executor_args['verbose'].write('After filtering, you have %i subjects, %i samples and %i features.\n' % (len(meta[col_subject].unique()), counts_internal.shape[1], counts_internal.shape[0]))

    meta_missing = meta[pd.isnull(meta[COL])]
    if meta_missing.shape[0] > 0:
        raise ValueError("There are %i samples in %i subjects having NaN in metadata-column '%s'!" % (meta_missing.shape[0], len(meta_missing[col_subject].unique())), col_collection_date)

    def pre_execute(workdir, args):
        m_sorted = args['sample_metadata'].sort_values(by=[col_subject, COL])
        m_sorted.to_csv('%s/sample_metadata.csv' % workdir, sep=",", index_label="sample_name")
        args['counts'].loc[:, m_sorted.index].T.to_csv('%s/counts_T.csv' % workdir, sep=",", index_label="feature")

        old_index = args['sample_metadata'].index.name
        if old_index is None:
            old_index = 'index'
        m = args['sample_metadata'].groupby(col_subject).head(1).reset_index()
        del m[old_index]
        m.set_index(col_subject).rename(columns={'sample_name': 'old_sample_name'}).to_csv('%s/subject_metadata.tsv' % workdir, sep="\t", index_label="sample_name")

        with open('%s/R.script' % workdir, 'w') as R:
            R.write("# for data \n")
            R.write("library(readr) # read tsv\n")
            R.write("#library(qiime2R) # read in Qiime artifacts\n")
            R.write("library(dplyr) # data formatting\n")
            R.write("library(yaml) # for read_qza() in qiime2R\n")
            R.write("library(tidyr)\n\n")
            R.write("# for computing\n")
            R.write("library(reticulate) # run py codes\n")
            R.write("library(phyloseq) # phyloseq object\n")
            R.write("library(vegan) # distance matrix\n")
            R.write("library(PERMANOVA) # permanova\n")
            R.write("library(randomForest) # random forest\n")
            R.write("library(PRROC) # roc and pr\n")
            R.write("library(tempted)\n\n")
            R.write("library(microTensor)\n")
            R.write("# for plotting\n")
            R.write("library(ggpubr)\n")
            R.write("library(ggplot2)\n")
            R.write("library(gridExtra)\n")
            R.write("library(RColorBrewer)\n")
            R.write("library(plotly)\n\n")

            R.write("# load data\n")
            R.write("meta <- read.csv(\"%s/sample_metadata.csv\", row.names=1)\n" % workdir)
            R.write("counts <- read.csv(\"%s/counts_T.csv\", row.names=1)\n\n" % workdir)
            R.write("# run tempted\n")
            R.write("datlist <- format_tempted(counts, meta$%s, meta$%s, threshold=%f, pseudo=0.5, transform='%s')\n" % (
                COL, col_subject, 1-drop_feature_lessInRatioSamples, 'clr' if apply_clr else 'none'))
            if apply_svd:
                R.write("svd <- svd_centralize(datlist, 1)\n")
            else:
                R.write("svd <- datlist\n")
            R.write("res_tempted <- tempted(svd$datlist, r = %s, resolution = 101, smooth=1e-6)\n\n" % components)

            R.write("# export data\n")
            R.write("write.table(res_tempted$Phi_hat, file=\"%s/Phi_hat.csv\", quote=FALSE, sep=\"\\t\")\n" % workdir)
            R.write("write.table(res_tempted$A_hat, file=\"%s/A_hat.csv\", quote=FALSE, sep=\"\\t\", col.names=NA)\n" % workdir)
            R.write("write.table(res_tempted$B_hat, file=\"%s/B_hat.csv\", quote=FALSE, sep=\"\\t\", col.names=NA)\n" % workdir)
            R.write("write.table(res_tempted$Lambda, file=\"%s/lambda.csv\", col.names=\"Lambda\", sep=\",\")\n" % workdir)
            R.write("write.table(res_tempted$r_square, file=\"%s/r_square.csv\", col.names=\"r_square\", sep=\",\")\n" % workdir)
            R.write("write.table(datlist, file=\"%s/datlist.csv\", quote=FALSE, sep=\"\\t\")\n" % workdir)

        # dry = executor_args['dry'] if 'dry' in executor_args else True
        # cluster_run(['cat %s/R.script | R --vanilla' % workdir], environment=settings.TEMPTED_ENV,
        #             jobname='R_tempted',
        #             result="%s/r_square.csv" % workdir,
        #             ppn=1,
        #             pmem=pmem,
        #             walltime='1:00:00',
        #             dry=dry,
        #             wait=True, use_grid=executor_args.get('use_grid', True))

    def commands(workdir, ppn, args):
        commands = []

        # execute the R tempted program in it's own conda env
        param_usegrid = executor_args.get('use_grid', True)
        rcmd = get_conda_activate_cmd(param_usegrid, settings.TEMPTED_ENV)
        if rcmd.endswith('; ') and (param_usegrid == False):
            rcmd = rcmd[:-2]
        commands.append(rcmd)
        commands.append('cat %s/R.script | R --vanilla' % workdir)
        #commands.append('%s cat %s/R.script | R --vanilla' % (get_conda_activate_cmd(executor_args.get('use_grid', True), settings.TEMPTED_ENV), workdir))

        # collect tempted results and create an PCoA like file
        commands.extend([
            'echo "Eigvals\t%i" > %s/ordination.txt' % (components, workdir),
            'tail -n +2 %s/lambda.csv | cut -f 2 -d "," | xargs | tr " " "\t" >> %s/ordination.txt' % (workdir, workdir),
            'echo "" >> %s/ordination.txt' % workdir,
            'echo "Proportion explained\t%i" >> %s/ordination.txt' % (components, workdir),
            'tail -n +2 %s/r_square.csv | cut -f 2 -d "," | xargs | tr " " "\t" >> %s/ordination.txt' % (workdir, workdir),
            'echo "" >> %s/ordination.txt' % workdir,
            'echo "Species\t0\t0" >> %s/ordination.txt' % workdir,
            'echo "" >> %s/ordination.txt' % workdir,
            'echo "Site\t%i\t%i" >> %s/ordination.txt' % (len(subjects), components, workdir),
            'tail -n +2 %s/A_hat.csv >> %s/ordination.txt' % (workdir, workdir),
            'echo "" >> %s/ordination.txt' % workdir,
            'echo "Biplot\t0\t0" >> %s/ordination.txt' % workdir,
            'echo "" >> %s/ordination.txt' % workdir,
            'echo "Site constraints\t0\t0" >> %s/ordination.txt' % workdir,
        ])

        rcmd = get_conda_activate_cmd(param_usegrid, settings.QIIME2_ENV)
        if rcmd.endswith('; ') and (param_usegrid == False):
            rcmd = rcmd[:-2]
        commands.append(rcmd)

        commands.append('qiime tools import --input-path %s/ordination.txt --output-path %s/ordination.qza --type PCoAResults' % (workdir, workdir))

        commands.append('qiime emperor plot --i-pcoa %s/ordination.qza --m-metadata-file %s/subject_metadata.tsv  --o-visualization %s/emperor_tempted%s.qzv' % (workdir, workdir, workdir, infix))

        return commands

    def post_execute(workdir, args):
        results = dict()

        os.makedirs(fp_results, exist_ok=True)
        shutil.copy(
            "%s/emperor_tempted%s.qzv" % (workdir, infix), fp_results)
        results['emperor'] = fp_results

        results['ordination'] = OrdinationResults.read(open('%s/ordination.txt' % workdir))

        results['subject_metadata'] = pd.read_csv('%s/subject_metadata.tsv' % workdir, sep="\t", index_col=0)
        results['temporal_loadings'] = pd.read_csv('%s/Phi_hat.csv' % workdir, sep="\t")
        results['feature_loadings'] = pd.read_csv('%s/B_hat.csv' % workdir, sep="\t", index_col=0)
        results['datlist'] = pd.read_csv('%s/datlist.csv' % workdir, sep="\t")

        return results

    def post_cache(cache_results, pct=0.05, field='experiment'):
        """
        Parameters
        ----------
        pct : float
            Percentage of top/bottom ASVs whose abundance shall be combined and log ratio plotted.
        """
        fig, axes = plt.subplots(1, 1 + components, figsize=(5*(1+components), 5))
        ax = axes[0]

        # plot temporal loadings
        tempload = cache_results['results']['temporal_loadings'].stack().reset_index().rename(columns={'level_0': 'time', 'level_1': 'Component', 0: 'value'})
        minmaxtime = (meta[COL].min(), meta[COL].max())
        maxtemptedtime = tempload['time'].max()
        tempload['time'] = tempload['time'].apply(lambda x: ((minmaxtime[1] - minmaxtime[0]) / maxtemptedtime * x) + minmaxtime[0])
        sns.lineplot(tempload, x='time', y='value', hue='Component', ax=ax)
        ax.set_ylabel('Temporal Loading')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title='Component')

        # plot component loading
        datlist = cache_results['results']['datlist'].iloc[1:, :]
        pseudo = datlist.stack()[datlist.stack() != 0].min() / 2
        res = []
        for component in cache_results['results']['feature_loadings'].columns:
            top = datlist.loc[cache_results['results']['feature_loadings'][component].sort_values()[:int(cache_results['results']['feature_loadings'].shape[0] * pct)].index, :].sum()
            bottom = datlist.loc[cache_results['results']['feature_loadings'][component].sort_values()[-1 * int(cache_results['results']['feature_loadings'].shape[0] * pct):].index, :].sum()
            res.append(np.log((bottom + pseudo) / (top + pseudo)).rename(component))
        res = pd.concat(res, axis=1)
        res.index = list(map(lambda x: '.'.join(x.split('.')[1:]), res.index))
        cache_results['results']['ratio_feature'] = res

        plotdata = meta.merge(cache_results['results']['ratio_feature'], left_index=True, right_index=True, how='right')
        plotdata[COL+'normalized'] = plotdata[COL].apply(lambda x: ((minmaxtime[1] - minmaxtime[0]) / meta[COL].max() * x) + minmaxtime[0])
        for ax, pc in zip(axes[1:], cache_results['results']['ratio_feature'].columns):
            ax.set_title(pc)
            ax.set_xlabel('time')
            for grp, g in plotdata.groupby(field):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', np.RankWarning)
                    sns.regplot(data=g.dropna(subset=pc), y=pc, x=COL+'normalized', ci=95, order=3, ax=ax, label=grp)
                if ax == axes[-1]:
                    ax.legend(title=field, bbox_to_anchor=(1.05, 1), loc='upper left')
            dataminmax = (plotdata[pc].min(), plotdata[pc].max())
            ax.set_ylim((dataminmax[0] - (dataminmax[1] - dataminmax[0]) * 0.1,
                         dataminmax[1] + (dataminmax[1] - dataminmax[0]) * 0.1))
            ax.set_xlabel('time')

        cache_results['results']['figure'] = fig

        return cache_results

    return _executor('tempted',
                     {'counts': counts_internal.fillna(0.0),
                      'sample_metadata': meta,
                      },
                     pre_execute,
                     commands,
                     post_execute,
                     post_cache,
                     environment=environment,
                     ppn=ppn,
                     pmem=pmem,
                     **executor_args)
