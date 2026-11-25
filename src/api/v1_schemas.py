"""Contratos Pydantic versionados para el workspace web."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class UserView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: str
    display_name: str
    role: str
    is_active: bool
    created_at: datetime


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320)
    password: str = Field(min_length=8, max_length=256)
    display_name: str = Field(min_length=2, max_length=160)


class AdminUserCreate(BaseModel):
    email: str = Field(min_length=5, max_length=320)
    password: str = Field(min_length=8, max_length=256)
    display_name: str = Field(min_length=2, max_length=160)
    role: str = Field(default="usuario", pattern="^(admin|usuario)$")


class AdminUserUpdate(BaseModel):
    display_name: str | None = Field(default=None, min_length=2, max_length=160)
    password: str | None = Field(default=None, min_length=8, max_length=256)
    role: str | None = Field(default=None, pattern="^(admin|usuario)$")
    is_active: bool | None = None


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320)
    password: str = Field(min_length=1, max_length=256)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserView


class ProjectCreate(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=2000)


class ProjectView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    slug: str
    description: str | None
    owner_id: int
    created_at: datetime


class LayerView(BaseModel):
    id: int
    project_id: int
    name: str
    layer_type: str
    source_filename: str
    size_bytes: int
    checksum_sha256: str
    metadata: dict[str, Any]
    visible: bool
    opacity: float
    created_at: datetime
    content_url: str
    preview_url: str | None = None


class LayerRenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=180)


class DatasetRenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=180)


class BulkLayerDeleteRequest(BaseModel):
    layer_ids: list[int] = Field(min_length=1, max_length=100)


class BulkLayerDeleteView(BaseModel):
    deleted_layer_ids: list[int]


class JobCreate(BaseModel):
    job_type: str = Field(min_length=2, max_length=64)
    parameters: dict[str, Any] = Field(default_factory=dict)


class JobView(BaseModel):
    id: str
    project_id: int
    job_type: str
    status: str
    progress: float
    parameters: dict[str, Any]
    error_code: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class DatasetView(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    id: int
    project_id: int
    name: str
    size_bytes: int
    checksum_sha256: str
    dataset_schema: dict[str, Any] = Field(alias="schema")
    created_at: datetime


class AlgorithmView(BaseModel):
    id: str
    display_name: str
    available: bool
    reason: str | None = None
    capabilities: list[str]


class TrainingRequest(BaseModel):
    dataset_id: int
    algorithm_id: str = Field(default="random_forest", min_length=2, max_length=64)
    classification_mode: Literal["binary", "multiclass"] = "binary"
    selected_classes: list[str] | None = Field(default=None, min_length=2, max_length=255)
    target_column: str | None = Field(default=None, min_length=1, max_length=160)
    test_size: float = Field(default=0.30, gt=0.05, lt=0.5)
    auto_tune: bool = True
    cv_folds: int = Field(default=3, ge=3, le=10)
    search_iterations: int = Field(default=8, ge=1, le=100)
    optimize_threshold: bool = True
    tuning_metric: str = Field(default="f1", pattern="^(f1|roc_auc|average_precision)$")
    hyperparams: dict[str, Any] = Field(default_factory=dict)


class ExperimentView(BaseModel):
    id: str
    project_id: int
    dataset_id: int
    job_id: str
    algorithm_id: str
    status: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    model_artifact_id: str | None
    promoted: bool
    created_at: datetime
    updated_at: datetime


class ModelArtifactView(BaseModel):
    id: str
    project_id: int
    display_name: str
    algorithm_id: str
    feature_names: list[str]
    feature_contract: str
    classification_mode: Literal["binary", "multiclass"] = "binary"
    class_names: list[str] = Field(default_factory=list)
    positive_class_label: Any
    threshold: float
    checksum_sha256: str
    size_bytes: int
    reported_metrics: dict[str, Any] = Field(default_factory=dict)
    reported_metrics_source: str | None = None
    created_at: datetime


class PredictionRequest(BaseModel):
    input_layer_id: int
    experiment_id: str | None = None
    model_artifact_id: str | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class TesseraPreparationRequest(BaseModel):
    input_layer_id: int = Field(ge=1)
    model_artifact_id: str = Field(min_length=32, max_length=64)
    allow_coordinate_transfer: bool = False


class ModelEvaluationRequest(BaseModel):
    prediction_id: str = Field(min_length=1, max_length=64)
    reference_layer_id: int
    label_field: str = Field(min_length=1, max_length=160)
    positive_label: str = Field(min_length=1, max_length=120)
    negative_label: str | None = Field(default=None, max_length=120)
    all_other_labels_negative: bool = False
    labels_independent: bool = False


class PredictionView(BaseModel):
    id: str
    project_id: int
    job_id: str
    input_layer_id: int
    model_artifact_id: str
    threshold: float
    status: str
    summary: dict[str, Any]
    probability_layer_id: int | None
    binary_layer_id: int | None
    class_layer_id: int | None = None
    vector_layer_id: int | None
    created_at: datetime
    updated_at: datetime


class ServiceStatus(BaseModel):
    status: str
    api_version: str
    user: UserView


class GeeStatusView(BaseModel):
    status: str
    project_id: str | None = None
    source: str
    service_account_email: str | None = None
    message: str | None = None


class GeeDriveStatusView(BaseModel):
    configured: bool
    connected: bool
    google_email: str | None = None
    gee_project_id: str | None = None
    oauth_client_source: str | None = None
    has_custom_oauth_client: bool = False
    redirect_uri: str | None = None
    message: str | None = None


class GeeDriveAuthorizationRequest(BaseModel):
    gee_project_id: str = Field(min_length=6, max_length=64)


class GeeDriveAuthorizationView(BaseModel):
    authorization_url: str


class GeeDriveCompleteRequest(BaseModel):
    code: str = Field(min_length=1, max_length=2048)
    state: str = Field(min_length=32, max_length=256)


class GeeDriveExportRequest(BaseModel):
    asset_id: str | None = Field(default=None, min_length=16, max_length=512)
    layer_id: int | None = Field(default=None, ge=1)
    reference_year: int = Field(ge=2015, le=2100)
    export_mode: Literal["automatic", "single_file"] = "automatic"
    feature_contract: Literal["cerezo_sentinel2_50_v1", "cerezo_sentinel2_sentinel1_60_v1"] = "cerezo_sentinel2_50_v1"
    feature_suffix: str = Field(default="23", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9_-]+$")
    cloud_filter: float = Field(default=30, ge=0, le=100)
    scale: int = Field(default=10, ge=10, le=1000)
    buffer_m: int | None = Field(default=None, ge=0, le=10000)


class GeeAssetInspectRequest(BaseModel):
    asset_id: str = Field(min_length=16, max_length=512)
    credential_mode: str = Field(default="auto", pattern="^(auto|google|service)$")


class GeeAssetView(BaseModel):
    asset_id: str
    type: str
    title: str
    feature_count: int | None = None
    band_names: list[str] = Field(default_factory=list)
    bounds: list[float] | None = None


class GeeStackRequest(BaseModel):
    asset_id: str | None = Field(default=None, min_length=16, max_length=512)
    layer_id: int | None = Field(default=None, ge=1)
    reference_year: int = Field(default=2022, ge=2015, le=2100)
    feature_suffix: str = Field(default="23", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9_-]+$")
    cloud_filter: float = Field(default=30, ge=0, le=100)
    scale: int = Field(default=10, ge=10, le=1000)
    feature_contract: Literal["cerezo_sentinel2_50_v1", "cerezo_sentinel2_sentinel1_60_v1"] = "cerezo_sentinel2_50_v1"


class GeeDatasetRequest(GeeStackRequest):
    credential_mode: str = Field(default="auto", pattern="^(auto|google|service)$")
    points_per_feature: int = Field(default=17, ge=1, le=500)
    label_property: str = Field(default="ESPECIE", min_length=1, max_length=64)
    positive_label: str = Field(default="CEREZO", min_length=1, max_length=128)


class TesseraDatasetRequest(BaseModel):
    """Opt-in dataset profile using the pinned public TESSERA embeddings."""

    asset_id: str | None = Field(default=None, min_length=16, max_length=512)
    layer_id: int | None = Field(default=None, ge=1)
    feature_contract: Literal[
        "cerezo_tessera_v1_1_dclimate_2024_128_v1",
        "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1",
    ]
    reference_year: Literal[2024] = 2024
    feature_suffix: str = Field(default="23", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9_-]+$")
    cloud_filter: float = Field(default=20, ge=0, le=100)
    scale: int = Field(default=10, ge=10, le=1000)
    points_per_feature: int = Field(default=5, ge=1, le=500)
    label_property: str = Field(default="ESPECIE", min_length=1, max_length=64)
    positive_label: str = Field(default="CEREZO", min_length=1, max_length=128)
    classification_mode: Literal["binary", "multiclass"] = "binary"
    credential_mode: str = Field(default="auto", pattern="^(auto|google|service)$")
    allow_coordinate_transfer: bool = False
