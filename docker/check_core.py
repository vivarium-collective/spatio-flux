"""Run inside the compose image by check-compose-image.sh: the image's process-bigraph core has what this workspace's
composites need on compose-api, whose runner builds its core with allocate_core() (bigraph-schema's discovery of the
installed packages) and nothing from the workspace's own build_core().

    python - <distribution> <workspace.yaml text> < check_core.py

- vivarium_workbench is not in the image: it runs the package, not the dashboard.
- Each of the distribution's packages imports. One that does not has none of its classes in the core, so the check
  fails, and says whether the image lacks a Python dependency or a system library.
- Every Process and Step class the distribution's packages define is in the core under its dotted name, the address
  vivarium-workbench sends compose-api (local:<module>.<class>). Fails otherwise.
- The modules are walked as discovery walks them (bigraph_schema/package/discover.py): test scaffolding (tests,
  testing, test_*) is skipped, and a submodule that fails to import is skipped, its classes with it. That is a warning,
  except for the distribution's command-line entry points (the generated cli module needs the `cli` extra, which the
  image leaves out): they are not process modules.
- Each Catalog module in workspace.yaml's imports: a warning when the image cannot import it, when one of its Process or
  Step classes is not in the core (discovery walks only a distribution that depends on bigraph-schema, installed as a
  wheel), and for each type its own registration (looked up and fallen back on as the workspace's generated core.py
  does) adds that the core lacks: the workspace's build_core chains it, compose-api's runner does not, so a composite
  that uses the type runs in the dashboard and fails on compose-api. Its modules that do not import are noted.

Types are compared by name: a registration that changes a type the core already has is not seen.
"""

import importlib
import importlib.metadata as md
import importlib.util
import inspect
import pkgutil
import re
import sys

from process_bigraph import Process, Step, allocate_core

# bigraph_schema/package/discover.py: SKIP_SUBMODULES and _should_skip_submodule.
SKIP = frozenset({"tests", "testing"})
# The workspace's generated core.py (_chain_installed_module_cores): where a Catalog module's registration is looked up.
REGISTRATIONS = (("{}.core", "build_core"), ("{}", "build_core"), ("{}", "register_types"))


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def described(error):
    return f"{type(error).__name__}: {error}"


def advice(error):
    """What to change when a module does not import, or nothing (an error the module raises itself)."""
    if isinstance(error, ImportError) and "cannot open shared object file" in str(error):
        return ("; the image lacks a system library: install its Debian package in docker/compose.Dockerfile's final "
                "stage")
    if isinstance(error, ImportError):
        return "; add what it imports to pyproject.toml's dependencies"
    return ""


def is_module(name):
    """Whether ``name`` (a top-level name of the distribution's files) is a module: a file such as LICENSE, placed at
    the top of site-packages by the build, is listed by packages_distributions() too."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def entry_points(distribution):
    """{module: script name} for the distribution's command-line entry points."""
    scripts = md.distribution(distribution).entry_points
    return {ep.module: ep.name for ep in scripts if ep.group in ("console_scripts", "gui_scripts")}


def walk(name, failed):
    """The modules of package ``name`` that import, as discovery walks them; ``failed`` collects (module, error)."""
    try:
        module = importlib.import_module(name)
    except Exception as e:  # discovery skips a module that fails to import, whatever it raises
        failed.append((name, e))
        return
    yield module
    for info in pkgutil.iter_modules(getattr(module, "__path__", [])):
        if info.name in SKIP or info.name.startswith("test_"):
            continue
        yield from walk(f"{name}.{info.name}", failed)


def classes(package, links, failed):
    """(found, missing): the dotted names of the Process and Step classes ``package`` defines, in ``links`` or not."""
    found, missing = [], []
    for module in walk(package, failed):
        for _, cls in inspect.getmembers(module, inspect.isclass):
            own = cls.__module__ == module.__name__
            if own and issubclass(cls, (Process, Step)) and cls not in (Process, Step):
                address = f"{cls.__module__}.{cls.__name__}"  # discovery's registration key
                (found if address in links else missing).append(address)
    return found, missing


def registered_types(package):
    """(where, type names) of the first registration of a Catalog module that runs on a fresh core, falling through
    on failure as the generated core.py does; (None, failures) when none does."""
    failures = []
    for module, attribute in REGISTRATIONS:
        module = module.format(package)
        try:
            register = getattr(importlib.import_module(module), attribute, None)
        except ModuleNotFoundError as e:
            if e.name != module:  # the module is there, something it imports is not
                failures.append(f"{module} ({described(e)})")
            continue
        except Exception as e:
            failures.append(f"{module} ({described(e)})")
            continue
        if not callable(register):
            continue
        fresh = allocate_core()
        try:
            registered = register(fresh)
        except Exception as e:
            failures.append(f"{module}.{attribute} ({described(e)})")
            continue
        return f"{module}.{attribute}", set((fresh if registered is None else registered).registry)
    return None, failures


def check_package(distribution, links):
    project = normal(distribution)
    packages = sorted(p for p, dists in md.packages_distributions().items()
                      if project in map(normal, dists) and is_module(p))
    if not packages:
        raise SystemExit(f"the image has no package of the distribution {distribution}")
    scripts = entry_points(distribution)
    found, missing, failed = [], [], []
    for package in packages:
        f, m = classes(package, links, failed)
        found += f
        missing += m
    unimportable = []
    for name, error in failed:
        script = next((s for module, s in scripts.items() if module == name or module.startswith(name + ".")), None)
        if script:
            print(f"{name} is not in the image: it is the command line ({script}), not a process module "
                  f"({described(error)})")
        elif name in packages:
            unimportable.append(f"{name} ({described(error)}{advice(error)})")
        else:
            print(f"::warning::the image cannot import {name} ({described(error)}): its Process and Step classes, if "
                  f"any, cannot run on compose-api{advice(error)}")
    if unimportable:
        raise SystemExit(f"the image cannot import the workspace's package, so none of its classes is in the core: "
                         f"{'; '.join(unimportable)}")
    if missing:
        raise SystemExit(f"not in the image's process-bigraph core under their dotted names: {missing}")
    print(f"no vivarium_workbench; package {', '.join(packages)}: {len(found)} Process/Step classes, each in the core")


def check_catalog(name, package, links, types):
    failed = []
    found, missing = classes(package, links, failed)
    if failed and failed[0][0] == package:
        print(f"::warning::{name}: the image cannot import {package} ({described(failed[0][1])}): its processes and "
              "types are not on compose-api")
        return
    for module, error in failed:
        print(f"{name}: {module} is not in the image ({described(error)}): its classes, if any, are not on compose-api")
    if missing:
        print(f"::warning::{name}: Process/Step classes not in compose-api's core: {missing}. Discovery finds a "
              "Catalog module's classes only when its distribution depends on bigraph-schema and its modules import")
    where, own = registered_types(package)
    if where is None:
        if own:
            print(f"::warning::{name}: its registration failed ({'; '.join(own)}): its types are not checked")
        else:
            print(f"{name}: {len(found)} Process/Step classes in the core, no registration of its own")
        return
    absent = sorted(own - types)
    if absent:
        print(f"::warning::{name}: {where} registers types compose-api's runner does not have: {absent}. A "
              "composite that uses them fails on compose-api. The fix is in that module: register them where "
              "process-bigraph's discovery finds them, a register_types(core) function defined (not imported) "
              "in one of its modules, its distribution depending on bigraph-schema")
    else:
        print(f"{name}: {len(found)} Process/Step classes and every type {where} registers, all in the core")


def main(distribution, workspace_yaml):
    if importlib.util.find_spec("vivarium_workbench") is not None:
        raise SystemExit("vivarium_workbench is in the image: the compose image holds the package, not the dashboard; "
                         "keep vivarium-workbench out of pyproject.toml's dependencies (the dashboard extra has it)")
    core = allocate_core()
    links, types = set(core.link_registry), set(core.registry)  # copies: a Catalog module's registration comes later
    check_package(distribution, links)

    try:
        import yaml
    except ImportError:
        print("pyyaml is not in the image: the Catalog modules are not checked")
        return
    imports = (yaml.safe_load(workspace_yaml) or {}).get("imports") or {}
    for name, spec in (imports.items() if isinstance(imports, dict) else ()):
        spec = spec if isinstance(spec, dict) else {}
        check_catalog(name, (spec.get("package") or str(name)).replace("-", "_"), links, types)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
