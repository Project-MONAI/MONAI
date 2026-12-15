# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tarfile
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.error import ContentTooShortError, HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen, urlretrieve

from monai.config.type_definitions import PathLike
from monai.utils import MONAIEnvVars, look_up_option, min_version, optional_import
from monai.utils.deprecate_utils import warn_deprecated

requests, has_requests = optional_import("requests")
gdown, has_gdown = optional_import("gdown", "4.7.3")
BeautifulSoup, has_bs4 = optional_import("bs4", name="BeautifulSoup")

if TYPE_CHECKING:
    from tqdm import tqdm

    has_tqdm = True
else:
    tqdm, has_tqdm = optional_import("tqdm", "4.47.0", min_version, "tqdm")

__all__ = [
    "HashCheckError",
    "check_hash",
    "create_temp_dir",
    "download_url",
    "extractall",
    "download_and_extract",
    "get_logger",
    "SUPPORTED_HASH_TYPES",
]

DEFAULT_FMT = "%(asctime)s - %(levelname)s - %(message)s"
SUPPORTED_HASH_TYPES = {"md5": hashlib.md5, "sha1": hashlib.sha1, "sha256": hashlib.sha256, "sha512": hashlib.sha512}


class HashCheckError(ValueError):
    pass


def get_logger(
    module_name: str = "monai.apps",
    fmt: str = DEFAULT_FMT,
    datefmt: str | None = None,
    logger_handler: logging.Handler | None = None,
) -> logging.Logger:
    """
    Get a `module_name` logger with the specified format and date format.
    By default, the logger will print to `stdout` at the INFO level.
    If `module_name` is `None`, return the root logger.
    `fmt` and `datafmt` are passed to a `logging.Formatter` object
    (https://docs.python.org/3/library/logging.html#formatter-objects).
    `logger_handler` can be used to add an additional handler.
    """
    adds_stdout_handler = module_name is not None and module_name not in logging.root.manager.loggerDict
    logger = logging.getLogger(module_name)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    if adds_stdout_handler:  # don't add multiple stdout or add to the root
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    if logger_handler is not None:
        logger.addHandler(logger_handler)
    return logger


# apps module-level default logger
logger = get_logger("monai.apps")
__all__.append("logger")


def _basename(p: PathLike) -> str:
    """get the last part of the path (removing the trailing slash if it exists)"""
    sep = os.path.sep + (os.path.altsep or "") + "/ "
    return Path(f"{p}".rstrip(sep)).name


def _download_with_progress(url: str, filepath: Path, progress: bool = True) -> None:
    """
    Retrieve file from `url` to `filepath`, optionally showing a progress bar.
    """
    try:
        if has_tqdm and progress:

            class TqdmUpTo(tqdm):
                """
                Provides `update_to(n)` which uses `tqdm.update(delta_n)`.
                Inspired by the example in https://github.com/tqdm/tqdm.
                """

                def update_to(self, b: int = 1, bsize: int = 1, tsize: int | None = None) -> None:
                    """
                    Args:
                        b: number of blocks transferred so far, default: 1.
                        bsize: size of each block (in tqdm units), default: 1.
                        tsize: total size (in tqdm units). if None, remains unchanged.
                    """
                    if tsize is not None:
                        self.total = tsize
                    self.update(b * bsize - self.n)  # will also set self.n = b * bsize

            with TqdmUpTo(unit="B", unit_scale=True, unit_divisor=1024, miniters=1, desc=_basename(filepath)) as t:
                urlretrieve(url, filepath, reporthook=t.update_to)
        else:
            if not has_tqdm and progress:
                warnings.warn("tqdm is not installed, will not show the downloading progress bar.")
            urlretrieve(url, filepath)
    except (URLError, HTTPError, ContentTooShortError, OSError) as e:
        logger.error(f"Download failed from {url} to {filepath}.")
        raise e


def confined_path(
    root: PathLike,
    relative: PathLike,
    *,
    require_existing_dir: bool = False,
    allow_subdirs: bool = True,
    create_parents: bool = False,
) -> Path:
    """
    Join ``relative`` onto ``root`` and require that the resolved result stays inside ``root``.

    This is the shared containment primitive for every place MONAI writes a file to a path built
    from a name it did not choose (archive members, remote download manifests, paths read from a
    config file). It resolves both ``root`` and the joined target before comparing, so a symlinked
    base directory (for example ``/tmp`` -> ``/private/tmp`` on macOS) does not cause a false
    rejection, and uses :meth:`~pathlib.Path.is_relative_to` so a sibling prefix (``/x/foo2`` vs
    ``/x/foo``) is not treated as inside.

    Note:
        Resolution follows symlinks that already exist, which stops ``..`` and symlinked-parent
        escapes at check time. It does not defend against a symlink planted inside ``root`` between
        this check and a later write (TOCTOU); callers that extract untrusted archives must also
        reject symlink/hardlink members (see :func:`safe_extract_member`).

    Args:
        root: the directory the result must stay inside.
        relative: the untrusted name to join onto ``root``. An absolute value is rejected unless it
            already resolves inside ``root``.
        require_existing_dir: when True, raise unless ``root`` is an existing directory.
        allow_subdirs: when False, the result must be a direct child of ``root`` (reject ``a/b``).
        create_parents: when True, create the parent directory of the result before returning.

    Returns:
        The resolved absolute target path.

    Raises:
        ValueError: if ``root`` is required to exist and does not, if the resolved target is
            ``root`` itself or escapes ``root``, or if ``allow_subdirs`` is False and the target is
            nested below ``root``.
    """
    root_path = Path(root).resolve()
    if require_existing_dir and not root_path.is_dir():
        raise ValueError(f"Expected an existing directory, got: {root!r}.")
    target = Path(root_path, relative).resolve()
    if target == root_path or not target.is_relative_to(root_path):
        raise ValueError(f"Unsafe path: {str(relative)!r} does not stay inside {str(root_path)!r}.")
    if not allow_subdirs and target.parent != root_path:
        raise ValueError(f"Unsafe path: {str(relative)!r} must be a direct child of {str(root_path)!r}.")
    if create_parents:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def safe_extract_member(member, extract_to):
    """Securely verify compressed package member paths to prevent path traversal attacks"""
    # Get member path (handle different compression formats)
    if hasattr(member, "filename"):
        member_path = member.filename  # zipfile
    elif hasattr(member, "name"):
        member_path = member.name  # tarfile
    else:
        member_path = str(member)

    if hasattr(member, "issym") and member.issym():
        raise ValueError(f"Symbolic link detected in archive: {member_path}")
    if hasattr(member, "islnk") and member.islnk():
        raise ValueError(f"Hard link detected in archive: {member_path}")

    member_path = os.path.normpath(member_path)

    # Archive-specific: a member name must never be absolute or contain `..`.
    if os.path.isabs(member_path) or ".." in member_path.split(os.sep):
        raise ValueError(f"Unsafe path detected in archive: {member_path}")

    # Shared containment check (resolve both sides, stay inside the extraction root).
    # Return the resolved destination that passed the check, so the path written matches the path
    # that was validated even when ``extract_to`` contains a symlink.
    try:
        return str(confined_path(extract_to, member_path))
    except ValueError as e:
        raise ValueError(f"Unsafe path: path traversal {member_path}") from e


def check_hash(filepath: PathLike, val: str | None = None, hash_type: str = "sha256") -> bool:
    """
    Verify hash signature of specified file.

    Args:
        filepath: path of source file to verify hash value.
        val: expected hash value of the file.
        hash_type: type of hash algorithm to use, default is `"sha256"`.
            The supported hash types are `"md5"`, `"sha1"`, `"sha256"`, `"sha512"`.
            See also: :py:data:`monai.apps.utils.SUPPORTED_HASH_TYPES`.

    .. versionchanged:: 1.7
        The default `hash_type` changed from "md5" to "sha256" for stronger integrity verification.
        Pass `hash_type="md5"` explicitly to verify against MD5 hashes.
    """
    if val is None:
        warnings.warn(f"No hash value provided for {filepath}; file integrity is NOT verified.", stacklevel=2)
        return True
    actual_hash_func = look_up_option(hash_type.lower(), SUPPORTED_HASH_TYPES)

    actual_hash = actual_hash_func(usedforsecurity=False)  # allows checks on FIPS enabled machines

    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                actual_hash.update(chunk)
    except Exception as e:
        logger.error(f"Exception in check_hash: {e}")
        return False
    if val != actual_hash.hexdigest():
        logger.error(f"check_hash failed {actual_hash.hexdigest()}.")
        return False

    logger.info(f"Verified '{_basename(filepath)}', {hash_type}: {val}.")
    return True


def download_url(
    url: str,
    filepath: PathLike = "",
    hash_val: str | None = None,
    hash_type: str | None = None,
    progress: bool = True,
    **gdown_kwargs: Any,
) -> None:
    """
    Download file from specified URL link, support process bar and hash check.

    Args:
        url: source URL link to download file.
        filepath: target filepath to save the downloaded file (including the filename).
            If undefined, `os.path.basename(url)` will be used.
        hash_val: expected hash value to validate the downloaded file.
            if None, skip hash validation.
        hash_type: type of hash algorithm to use, default is None which will select `"sha256"`.
            The supported hash types are `"md5"`, `"sha1"`, `"sha256"`, `"sha512"`.
        progress: whether to display a progress bar.
        gdown_kwargs: other args for `gdown` except for the `url`, `output` and `quiet`.
            these args will only be used if download from google drive.
            details of the args of it:
            https://github.com/wkentaro/gdown/blob/main/gdown/download.py

    Raises:
        RuntimeError: When the hash validation of the ``filepath`` existing file fails.
        RuntimeError: When a network issue or denied permission prevents the
            file download from ``url`` to ``filepath``.
        URLError: See urllib.request.urlretrieve.
        HTTPError: See urllib.request.urlretrieve.
        ContentTooShortError: See urllib.request.urlretrieve.
        IOError: See urllib.request.urlretrieve.
        HashCheckError: When the hash validation of the ``url`` downloaded file fails.
        PermissionError: When access is denied before the downloaded file has been
            moved to ``filepath``, including during destination setup or the move.
        NotADirectoryError: When a path component is not a directory before the
            downloaded file has been moved to ``filepath``. These filesystem
            exceptions remain suppressed during temporary-directory cleanup after
            a successful move.

    .. versionchanged:: 1.7
        The default `hash_type` changed from "md5" to None for stronger integrity verification. If this is left None
        when a `hash_val` value is provided, this will warn to explicitly set `hash_type` then choose sha256 hashing.
        Pass `hash_type="md5"` explicitly to verify against MD5 hashes and suppress the warning. In MONAI 1.8 the
        default will be set to "sha256".
    """
    if hash_val is not None and hash_type is None:
        warn_deprecated(
            "monai.apps.utils.download_url",
            'Default `hash_type` value changed to `None` from "md5" in MONAI 1.7, '
            "set to explicit value to suppress this warning. Defaulting to sha256 checking. In MONAI 1.8 the "
            'default will be set to "sha256".',
            stacklevel=3,
        )
        hash_type = "sha256"

    if not filepath:
        filepath = Path(".", _basename(url)).resolve()
        logger.info(f"Default downloading to '{filepath}'")
    filepath = Path(filepath)
    if filepath.exists():
        if not check_hash(filepath, hash_val, hash_type):
            raise HashCheckError(f"{hash_type} hash check of existing file failed: {filepath=}, expected {hash_type=}.")
        logger.info(f"File exists: {filepath}, skipped downloading.")
        return
    download_complete = False
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_name = Path(tmp_dir, _basename(filepath))
            if urlparse(url).netloc == "drive.google.com":
                if not has_gdown:
                    raise RuntimeError("To download files from Google Drive, please install the gdown dependency.")
                if "fuzzy" not in gdown_kwargs and not min_version(gdown, "6.0.0"):  # "fuzzy" dropped in gdown 6.0.0
                    gdown_kwargs["fuzzy"] = True  # default to true for flexible url
                gdown.download(url, f"{tmp_name}", quiet=not progress, **gdown_kwargs)
            elif urlparse(url).netloc == "cloud-api.yandex.net":
                with urlopen(url) as response:
                    code = response.getcode()
                    if code == 200:
                        download_url = json.load(response)["href"]
                        _download_with_progress(download_url, tmp_name, progress=progress)
                    else:
                        raise RuntimeError(
                            f"Download of file from {download_url}, received from {url} "
                            + f" to {filepath} failed due to network issue or denied permission."
                        )
            else:
                _download_with_progress(url, tmp_name, progress=progress)
            if not tmp_name.exists():
                raise RuntimeError(
                    f"Download of file from {url} to {filepath} failed due to network issue or denied permission."
                )
            if not check_hash(tmp_name, hash_val, hash_type):
                raise HashCheckError(
                    f"{hash_type} hash check of downloaded file failed: {url=}, "
                    f"{filepath=}, expected {hash_type}={hash_val}, "
                    f"The file may be corrupted or tampered with. "
                    "Please retry the download or verify the source."
                )
            file_dir = filepath.parent
            if file_dir:
                os.makedirs(file_dir, exist_ok=True)
            shutil.move(f"{tmp_name}", f"{filepath}")  # copy the downloaded to a user-specified cache.
            download_complete = True
    except (PermissionError, NotADirectoryError):  # project-monai/monai issue #3613 #3757 for windows
        # Retain only the historical post-publication cleanup exemption.
        if not download_complete:
            raise
    logger.info(f"Downloaded: {filepath}")


def _extract_zip(filepath, output_dir):
    with zipfile.ZipFile(filepath, "r") as zip_file:
        for member in zip_file.infolist():
            safe_path = safe_extract_member(member, output_dir)
            if member.is_dir():
                continue
            os.makedirs(os.path.dirname(safe_path), exist_ok=True)
            with zip_file.open(member) as source:
                with open(safe_path, "wb") as target:
                    shutil.copyfileobj(source, target)


def _extract_tar(filepath, output_dir):
    with tarfile.open(filepath, "r") as tar_file:
        for member in tar_file.getmembers():
            safe_path = safe_extract_member(member, output_dir)
            if not member.isfile():
                continue
            os.makedirs(os.path.dirname(safe_path), exist_ok=True)
            source = tar_file.extractfile(member)
            if source is not None:
                with source:
                    with open(safe_path, "wb") as target:
                        shutil.copyfileobj(source, target)


def extractall(
    filepath: PathLike,
    output_dir: PathLike = ".",
    hash_val: str | None = None,
    hash_type: str | None = None,
    file_type: str = "",
    has_base: bool = True,
) -> None:
    """
    Extract file to the output directory.
    Expected file types are: `zip`, `tar.gz` and `tar`.

    Args:
        filepath: the file path of compressed file.
        output_dir: target directory to save extracted files.
        hash_val: expected hash value to validate the compressed file.
            if None, skip hash validation.
        hash_type: type of hash algorithm to use, default is None which will select `"sha256"`.
        file_type: string of file type for decompressing. Leave it empty to infer the type from the filepath basename.
        has_base: whether the extracted files have a base folder. This flag is used when checking if the existing
            folder is a result of `extractall`, if it is, the extraction is skipped. For example, if A.zip is unzipped
            to folder structure `A/*.png`, this flag should be True; if B.zip is unzipped to `*.png`, this flag should
            be False.

    Raises:
        HashCheckError: When the hash validation of the ``filepath`` compressed file fails.
        NotImplementedError: When the ``filepath`` file extension is not one of [zip", "tar.gz", "tar"].

    .. versionchanged:: 1.6.1
        The default `hash_type` changed from "md5" to None for stronger integrity verification. If this is left None
        when a `hash_val` value is provided, this will warn to explicitly set `hash_type` then choose sha256 hashing.
        Pass `hash_type="md5"` explicitly to verify against MD5 hashes and suppress the warning. In MONAI 1.8 the
        default will be set to "sha256".
    """
    if hash_val is not None and hash_type is None:
        warn_deprecated(
            "monai.apps.utils.extractall",
            'Default `hash_type` value changed to `None` from "md5" in MONAI 1.7, '
            "set to an explicit value to suppress this warning. Defaulting to sha256 checking. In MONAI 1.8 the "
            'default will be set to "sha256".',
            stacklevel=3,
        )
        hash_type = "sha256"

    filepath = Path(filepath)
    if hash_val and not check_hash(filepath, hash_val, hash_type):
        raise HashCheckError(
            f"{hash_type} hash check of compressed file failed: " f"{filepath=}, expected {hash_type}={hash_val}."
        )
    if has_base:
        # the extracted files will be in this folder
        cache_dir = Path(output_dir, _basename(filepath).split(".")[0])
    else:
        cache_dir = Path(output_dir)
    if cache_dir.exists() and next(cache_dir.iterdir(), None) is not None:
        logger.info(f"Non-empty folder exists in {cache_dir}, skipped extracting.")
        return
    logger.info(f"Writing into directory: {output_dir}.")
    _file_type = file_type.lower().strip()
    if filepath.name.endswith("zip") or _file_type == "zip":
        _extract_zip(filepath, output_dir)
        return
    if filepath.name.endswith("tar") or filepath.name.endswith("tar.gz") or "tar" in _file_type:
        _extract_tar(filepath, output_dir)
        return
    raise NotImplementedError(
        f'Unsupported file type, available options are: ["zip", "tar.gz", "tar"]. name={filepath} type={file_type}.'
    )


def get_filename_from_url(data_url: str) -> str:
    """
    Get the filename from the URL link.
    """
    try:
        response = requests.head(data_url, allow_redirects=True)
        content_disposition = response.headers.get("Content-Disposition")
        if content_disposition:
            filename = re.findall('filename="?([^";]+)"?', content_disposition)
            if filename:
                return str(filename[0])
        if urlparse(data_url).netloc == "drive.google.com":
            response = requests.get(data_url)
            if "text/html" in response.headers.get("Content-Type", ""):
                soup = BeautifulSoup(response.text, "html.parser")
                filename_div = soup.find("span", {"class": "uc-name-size"})
                if filename_div:
                    return str(filename_div.find("a").text)
        return _basename(data_url)
    except Exception as e:
        raise Exception(f"Error processing URL: {e}") from e


def download_and_extract(
    url: str,
    filepath: PathLike = "",
    output_dir: PathLike = ".",
    hash_val: str | None = None,
    hash_type: str | None = None,
    file_type: str = "",
    has_base: bool = True,
    progress: bool = True,
) -> None:
    """
    Download file from URL and extract it to the output directory.

    Args:
        url: source URL link to download file.
        filepath: the file path of the downloaded compressed file.
            use this option to keep the directly downloaded compressed file, to avoid further repeated downloads.
        output_dir: target directory to save extracted files.
            default is the current directory.
        hash_val: expected hash value to validate the downloaded file.
            if None, skip hash validation.
        hash_type: type of hash algorithm to use, default is None which will select `"sha256"`.
        file_type: string of file type for decompressing. Leave it empty to infer the type from url's base file name.
        has_base: whether the extracted files have a base folder. This flag is used when checking if the existing
            folder is a result of `extractall`, if it is, the extraction is skipped. For example, if A.zip is unzipped
            to folder structure `A/*.png`, this flag should be True; if B.zip is unzipped to `*.png`, this flag should
            be False.
        progress: whether to display progress bar.
    """
    url_filename_ext = "".join(Path(get_filename_from_url(url)).suffixes)
    filepath_ext = "".join(Path(_basename(filepath)).suffixes)
    if filepath not in ["", "."]:
        if filepath_ext == "":
            new_filepath = Path(filepath).with_suffix(url_filename_ext)
            logger.warning(
                f"filepath={filepath}, which missing file extension. Auto-appending extension to: {new_filepath}"
            )
            filepath = new_filepath
    if filepath_ext and filepath_ext != url_filename_ext:
        raise ValueError(f"File extension mismatch: expected extension {url_filename_ext}, but get {filepath_ext}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        filename = filepath or Path(tmp_dir, get_filename_from_url(url)).resolve()
        download_url(url=url, filepath=filename, hash_val=hash_val, hash_type=hash_type, progress=progress)
        extractall(filepath=filename, output_dir=output_dir, file_type=file_type, has_base=has_base)


def create_temp_dir(directory: PathLike | None = None, delete_on_finalise: bool = False) -> str:
    """
    Creates or uses an existing temporary directory. If `directory` is given, this is used as the path to a directory
    which is created if it doesn't exist already. If `directory` is None, the value of the environment variable
    `MONAI_DATA_DIRECTORY` is used instead, if this is not present then a random temporary directory is chosen. If
    `delete_on_finalise` is True, or a random temp directory was created, the directory and its contents will be deleted
    when the process exits. This will not delete the `MONAI_DATA_DIRECTORY` in any situation.

    Args:
        directory: path to desired temporary directory, or None to use MONAI_DATA_DIRECTORY or choose a random one.
        delete_on_finalise: if True, the given or chosen directory and contents will be deleted when the process exits.

    Returns:
        The path to the existing or new temporary directory, if `directory` is given this will be returned, otherwise it
        will be the value of MONAI_DATA_DIRECTORY if present or the chosen random directory. This directory will exist.

    """
    if directory is None:
        directory = MONAIEnvVars.data_dir()
        delete_on_finalise = directory is None  # override argument so MONAI data directory isn't deleted by accident

        if directory is None:  # choose a temporary directory which will be deleted on exit
            directory = tempfile.mkdtemp()
    else:
        directory = str(directory)  # convert Path if given

    os.makedirs(directory, exist_ok=True)

    if delete_on_finalise:
        atexit.register(shutil.rmtree, directory, ignore_errors=True)

    return directory
