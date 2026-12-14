import re

import pandas as pd
from pandas.api.types import is_numeric_dtype

from ggmap import settings
from ggmap.execute import _executor
from ggmap.snippets import pandas2biom, biom2pandas


def picrust(counts, **executor_args):
    """Translate closed ref OTU tables into predicted meta-transcriptomics.

    Parameters
    ----------
    counts : Pandas.DataFrame
        OTU counts
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    One hash with following 8 tables:
    {'rfam': [c],
     'KEGG_Pathways': [c, c, c, c],
     'COG_Category': [c, c, c]}

    Install
    -------
    outdated, better use ggmap_picrust1 env from anaconda/sjanssen2 !

    conda create --name picrust python=2.7
    conda activate picrust
    mkdir $CONDA_PREFIX/src/
    cd $CONDA_PREFIX/src/
    wget https://github.com/picrust/picrust/releases/down \
        load/v1.1.3/picrust-1.1.3.tar.gz
    tar xzvf picrust-1.1.3.tar.gz
    pip install numpy
    pip install h5py
    pip install .
    download_picrust_files.py -t ko
    download_picrust_files.py -t cog
    download_picrust_files.py -t rfam
    """
    TYPES = ['rfam', 'ko', 'cog']

    def get_catname_levels(type_):
        levels = None
        category = None
        if type_ == 'ko':
            category = 'KEGG_Pathways'
            levels = list(range(1, 4))
        elif type_ == 'cog':
            category = 'COG_Category'
            levels = list(range(1, 3))
        elif type_ == 'rfam':
            category = 'Rfam'
            levels = []
        return category, levels

    def pre_execute(workdir, args):
        if all(map(lambda x: x.isdigit(), args['counts'].index)):
            pandas2biom(workdir+'/input.biom', args['counts'].fillna(0.0))
        else:
            raise ValueError(
                ('Not all features are numerical, that might point to the fact'
                 ' that your count table does not stem from closed reference '
                 'picking vs. Greengenes.'))

    def commands(workdir, ppn, args):
        commands = []

        # Normalize to copy number
        commands.append(('normalize_by_copy_number.py '
                         '-i "%s/input.biom" '
                         '-o "%s/normalized.biom"') %
                        (workdir, workdir))

        # PICRUSt prediction
        for type_ in TYPES:
            commands.append(('predict_metagenomes.py '
                             '-t %s '
                             '-i "%s/normalized.biom" '
                             '-o "%s/%s"') % (
                    type_, workdir, workdir, 'picrust_%s_coll-0.biom' % type_))

        # Collapse at higher hierarchy levels
        for type_ in TYPES:
            category, levels = get_catname_levels(type_)
            for level in levels:
                commands.append((
                    'categorize_by_function.py '
                    '-i "%s/picrust_%s_coll-0.biom" '
                    '-o "%s/picrust_%s_coll-%s.biom" -l %i -c %s') %
                    (workdir, type_, workdir, type_, level, level, category))

        return commands

    def post_execute(workdir, args):
        results = dict()
        for type_ in TYPES:
            category, levels = get_catname_levels(type_)
            results[category] = dict()
            for level in [0] + levels:
                results[category][level] = biom2pandas(
                    '%s/picrust_%s_coll-%s.biom' % (workdir, type_, level))
        return results

    return _executor('picrust',
                     {'counts': counts.fillna(0.0)},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=1,
                     environment=settings.PICRUST_ENV,
                     **executor_args)


def picrust2(counts, **executor_args):
    """Translate ASV tables into predicted meta-transcriptomics.

    Parameters
    ----------
    counts : Pandas.DataFrame
        feature-table
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    One hash with following keys:
    {'counts': {'COG': pd.DataFrame,
                'EC': pd.DataFrame,
                'KO': pd.DataFrame,
                'PFAM': pd.DataFrame,
                'TIGRFAM': pd.DataFrame,
                'PHENO': pd.DataFrame,
                'MetaCyc_pathways': pd.DataFrame},
     'taxonomy': {'COG': pd.Series,
                  'EC': pd.Series,
                  'KO': pd.Series,
                  'PFAM': pd.Series,
                  'TIGRFAM': pd.Series,
                  'PHENO': None,
                  'MetaCyc_pathways: pd.Series'},
     'NSTI': {'features': pd.Series,
              'samples': pd.Series}
    }
    where 'counts' are the translated metagenomic counts per sample
          'taxonomy' are vectors describing features more elaborately and features may collapse to sample "taxonomy" description
          'NSTI' = "Nearest Sequenced Taxon Index": This index reflects the average phylogenetic distance between each 16S rRNA gene sequence in their sample
    """
    # determine if features are ASVs or OTU-IDs
    IS_ASV = all(map(lambda x: re.sub("[ACGT]+", "", x.upper()) == "", counts.index))

    TYPES = ['16S','COG','EC','KO','PFAM','TIGRFAM','PHENO']

    def pre_execute(workdir, args):
        if IS_ASV:
            with open('%s/seqs.fna' % workdir, 'w') as f:
                for seq in args['counts'].index:
                    f.write('>%s\n%s\n' % (seq, seq))
        else:
            raise ValueError("picrust2 in ggmap does currently not support OTU tables.")

        pandas2biom('%s/table.biom' % workdir, counts)

    def commands(workdir, ppn, args):
        commands = []

        # Place reads into reference tree
        commands.append((
            'place_seqs.py '
            '-s %s/seqs.fna -o %s/out.tre -p %i '
            '--intermediate %s/intermediate/place_seqs') %
            (workdir, workdir, ppn, workdir))

        # Hidden-state prediction of gene families
        for _type in TYPES:
            # NSTI computation leads to identical results per _type.
            # Thus, we only do it for 16S.
            withNSTI = _type == '16S'
            commands.append((
                'hsp.py '
                '-i %s '
                '-t %s/out.tre '
                '-o %s/%s_predicted%s.tsv.gz '
                '-p %i '
                '%s') %
                (_type, workdir, workdir, _type, '_and_nsti' if withNSTI else '', ppn, '-n' if withNSTI else ''))
        # commands.append("cp /tmp/ana_picrust2/* -r %s" % workdir)

        # Generate metagenome predictions
        for _type in TYPES:
            if _type == '16S':
                continue
            commands.append((
                'metagenome_pipeline.py '
                '-i %s/table.biom '
                '-m %s/16S_predicted_and_nsti.tsv.gz '
                '-f %s/%s_predicted.tsv.gz '
                '-o %s/%s_metagenome_out ') %
                (workdir, workdir, workdir, _type, workdir, _type))

        # Pathway-level inference
        commands.append((
            'pathway_pipeline.py '
            '-i %s/EC_metagenome_out/pred_metagenome_unstrat.tsv.gz '
            '-o %s/pathways_out '
            '-p %i') %
            (workdir, workdir, ppn))

        # Add functional descriptions
        for _type in TYPES:
            if _type in ['16S', 'PHENO']:
                continue
            commands.append((
                'add_descriptions.py '
                '-i %s/%s_metagenome_out/pred_metagenome_unstrat.tsv.gz '
                '-m %s '
                '-o %s/%s_metagenome_out/pred_metagenome_unstrat_descrip.tsv.gz') %
                (workdir, _type, _type, workdir, _type))
        commands.append((
            'add_descriptions.py '
            '-i %s/pathways_out/path_abun_unstrat.tsv.gz '
            '-m METACYC '
            '-o %s/pathways_out/path_abun_unstrat_descrip.tsv.gz') %
            (workdir, workdir))

        return commands

    def post_execute(workdir, args):
        results = dict()

        results['counts'] = dict()
        for _type in TYPES:
            if _type in ['16S']:
                continue
            if _type == 'PHENO':
                results['counts'][_type] = pd.read_csv('%s/%s_metagenome_out/pred_metagenome_unstrat.tsv.gz' % (workdir, _type), compression='gzip', sep='\t', index_col=0)
            else:
                results['counts'][_type] = pd.read_csv('%s/%s_metagenome_out/pred_metagenome_unstrat_descrip.tsv.gz' % (workdir, _type), compression='gzip', sep='\t', index_col=0)
        results['counts']['MetaCyc_pathways'] = pd.read_csv('%s/pathways_out/path_abun_unstrat_descrip.tsv.gz' % workdir, compression='gzip', sep='\t', index_col=0)

        # split count table into real feature counts AND taxonomy series
        results['taxonomy'] = dict()
        for _type in results['counts'].keys():
            if 'description' in results['counts'][_type].columns:
                results['taxonomy'][_type] = results['counts'][_type]['description']
                del results['counts'][_type]['description']
            else:
                results['taxonomy'][_type] = None

        results['NSTI'] = {
            'features': pd.read_csv('%s/16S_predicted_and_nsti.tsv.gz' % workdir, compression='gzip', sep='\t', index_col=0, squeeze=True)['metadata_NSTI'],
            # all types return same NSTI samples values, thus we here arbitratily pick one
            'samples': pd.read_csv('%s/%s_metagenome_out/weighted_nsti.tsv.gz' % (workdir, 'COG'), compression='gzip', sep='\t', index_col=0, squeeze=True)}

        return results

    return _executor('picrust2',
                     {'counts': counts.fillna(0.0)},
                     pre_execute,
                     commands,
                     post_execute,
                     environment=settings.PICRUST2_ENV,
                     **executor_args)


def bugbase(counts, **executor_args):
    """BugBase is a microbiome analysis tool that determines high-level
       phenotypes present in microbiome samples.

    Parameters
    ----------
    counts : Pandas.DataFrame
        OTU counts
    executor_args:
        dry, use_grid, nocache, wait, walltime, ppn, pmem, timing, verbose

    Returns
    -------
    A dict of count tables, where every BugBase trait is one key-value pair,
    i.e. currently, following 9 traits get predicted:
      'Gram_Negative', 'Aerobic', 'Anaerobic', 'Stress_Tolerant',
      'Forms_Biofilms', 'Facultatively_Anaerobic', 'Potentially_Pathogenic',
      'Contains_Mobile_Elements', 'Gram_Positive'
    Input counts get normalized as with Picrust.

    Install
    -------
    conda create --name bugbase
    conda activate bugbase
    mkdir -p $CONDA_PREFIX/src
    cd $CONDA_PREFIX/src
    git clone https://github.com/knights-lab/BugBase
    export BUGBASE_PATH=$CONDA_PREFIX/src/BugBase
    sudo apt-get install gfortran libblas-dev liblapack-dev
    mkdir -p $CONDA_PREFIX/etc/conda/activate.d/
    edit: $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
        #!/bin/bash
        module load R
        export PATH=$CONDA_PREFIX/src/BugBase/bin:$PATH
        export BUGBASE_PATH=$CONDA_PREFIX/src/BugBase
    bash $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
    ./bin/run.bugbase.r
    """
    def pre_execute(workdir, args):
        if is_numeric_dtype(args['counts'].index) \
                or all(map(lambda x: x.isdigit(), args['counts'].index)):
            args['counts'].to_csv('%s/input.txt' % workdir, sep="\t")
        else:
            raise ValueError(
                ('Not all features are numerical, that might point to the fact'
                 ' that your count table does not stem from closed reference '
                 'picking vs. Greengenes.'))
        if args['counts'].max().max() < 1:
            raise ValueError('You need to insert frequencies, '
                             'not relative abundances')

    def commands(workdir, ppn, args):
        commands = []

        commands.append('run.bugbase.r -i %s/input.txt -a -o %s/results' %
                        (workdir, workdir))

        return commands

    def post_execute(workdir, args):
        normalized_counts = pd.read_csv(
            '%s/results/normalized_otus/16s_normalized_otus.txt' % workdir,
            sep="\t", index_col=0)
        # normalize to abundances
        normalized_counts /= normalized_counts.sum()
        contrib_otus = pd.read_csv(
            '%s/results/otu_contributions/contributing_otus.txt' % workdir,
            sep="\t", index_col=0)

        results = dict()
        for trait in contrib_otus.columns:
            results[trait] = pd.DataFrame(
                (normalized_counts.values.T * contrib_otus[trait].values).T,
                index=normalized_counts.index,
                columns=normalized_counts.columns)

        return results

    return _executor('bugbase',
                     {'counts': counts.fillna(0.0)},
                     pre_execute,
                     commands,
                     post_execute,
                     ppn=1,
                     environment=settings.BUGBASE_ENV,
                     **executor_args)
