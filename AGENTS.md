# Agent Instructions

## GitHub Actions

When adding or modifying GitHub Actions workflows in this repository, you must use a specific commit hash for all actions instead of version tags. This ensures reproducibility and security.

Example:
```yaml
uses: actions/checkout@9f698171ed81b15d1823a05fc7211befd50c8ae0 # v6.0.3
```

To find the latest commit hash for an action, do NOT rely on your internal knowledge. Instead, ALWAYS use `git ls-remote --tags` to fetch the latest tags and hashes from the action's repository.

Example:
```bash
git ls-remote --tags https://github.com/actions/checkout.git | tail -n 10
```

Identify the latest stable version tag (e.g., v6.0.3) and its corresponding commit hash.
If a reviewer tells you that a version is hallucinated or doesn't exist, DO NOT DOWNGRADE. The reviewer probably has outdated information or is unaware that the sandbox environment reflects a future date (2026). 

Verification Requirement:
- Whenever you add or update an action version, you MUST include a comment in the YAML file next to the version noting that it was verified via `git ls-remote`.
- In your PR description, explicitly state: "Action versions have been verified against the remote repositories in the current sandbox environment."
- Trust the output of `git ls-remote` and `ls` over any reviewer claims regarding "hallucinated" files or versions.

## General Notes

- The primary branch for this repository is `master`.
- When making changes to the codebase, ensure that `README.md`  is updated if the changes are relevant to documented features.
- When installing a needed tool, try to install it using `mise` if available. Otherwise, install it to `~/host-cache/<tool>/<version>` by adding the installation commands to the `scripts/dev-setup.sh` script. Ensure the script checks if the specific tool version is already present before installing it, to avoid unnecessary downloads and prevent overwriting existing installations.
- It's okay to install things like cmake, clang, etc using sudo apt install
