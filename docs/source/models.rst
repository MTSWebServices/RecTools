Models
======

.. _models:

.. currentmodule:: rectools

Details of RecTools Models
--------------------------


+-----------------------------+-------------------+---------------------+---------------------+
| Model                       | Supports features | Recommends for warm | Recommends for cold |
+=============================+===================+=====================+=====================+
| SASRecModel                 | Yes               | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| BERT4RecModel               | Yes               | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| DSSMModel                   | Yes               | Yes                 | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| EASEModel                   | No                | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| ImplicitALSWrapperModel     | Yes               | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| ImplicitBPRWrapperModel     | No                | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| ImplicitItemKNNWrapperModel | No                | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| LightFMWrapperModel         | Yes               | Yes                 | Yes                 |
+-----------------------------+-------------------+---------------------+---------------------+
| LightGCNModel               | No                | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| PopularModel                | No                | No                  | Yes                 |
+-----------------------------+-------------------+---------------------+---------------------+
| PopularInCategoryModel      | No                | No                  | Yes                 |
+-----------------------------+-------------------+---------------------+---------------------+
| PureSVDModel                | No                | No                  | No                  |
+-----------------------------+-------------------+---------------------+---------------------+
| RandomModel                 | No                | No                  | Yes                 |
+-----------------------------+-------------------+---------------------+---------------------+


Semantic IDs
------------

Semantic IDs represent an item by a short hierarchy of codes built from its content embeddings,
so similar items share code prefixes and their parameters.
``rectools.models.semantic_ids.ResidualKMeansQuantizer`` builds codes with residual k-means,
``rectools.models.semantic_ids.semantic_ids_to_item_features`` turns them into categorical item features
``sid_1..sid_L`` in ``prefix`` or ``unigram`` mode. Use them in ``SASRecModel`` and ``BERT4RecModel``
through ``CatFeaturesItemNet``, no model changes are needed:

.. code-block:: python

    quantizer = ResidualKMeansQuantizer(n_levels=3, codebook_size=256).fit(embeddings)
    features = semantic_ids_to_item_features(item_ids, quantizer.transform(embeddings), mode="prefix")
    dataset = Dataset.construct(interactions, item_features_df=features, cat_item_features=["sid_1", "sid_2", "sid_3"])
    model = SASRecModel(item_net_block_types=(IdEmbeddingsItemNet, CatFeaturesItemNet))

Building semantic IDs needs only ``numpy``, ``pandas`` and ``scipy``. Pass features only for items
from interactions, otherwise other items are added to the dataset as warm items.
See :doc:`examples/tutorials/semantic_ids_tutorial`.


See the API documentation for further details on Models:

.. currentmodule:: rectools

.. moduleautosummary::
   :toctree: api/
   :template: custom-module-template.rst
   :recursive:

   rectools.models
