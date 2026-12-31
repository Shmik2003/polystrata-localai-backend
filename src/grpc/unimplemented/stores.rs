//! Stores UNIMPLEMENTED RPCs.

use crate::backend;
use tonic::{Request, Response, Status};

pub(crate) async fn stores_set_impl(
    _request: Request<backend::StoresSetOptions>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented("StoresSet is not yet implemented"))
}

pub(crate) async fn stores_delete_impl(
    _request: Request<backend::StoresDeleteOptions>,
) -> Result<Response<backend::Result>, Status> {
    Err(Status::unimplemented("StoresDelete is not yet implemented"))
}

pub(crate) async fn stores_get_impl(
    _request: Request<backend::StoresGetOptions>,
) -> Result<Response<backend::StoresGetResult>, Status> {
    Err(Status::unimplemented("StoresGet is not yet implemented"))
}

pub(crate) async fn stores_find_impl(
    _request: Request<backend::StoresFindOptions>,
) -> Result<Response<backend::StoresFindResult>, Status> {
    Err(Status::unimplemented("StoresFind is not yet implemented"))
}
