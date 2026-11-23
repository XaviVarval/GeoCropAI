-- GeoCrop Studio does not use AOIs. The extent of each uploaded layer is the
-- spatial scope for preview and prediction. This migration removes the empty
-- legacy tables created by the first foundation migration.
DROP TABLE IF EXISTS studio_aoi_versions;
DROP TABLE IF EXISTS studio_aois;
