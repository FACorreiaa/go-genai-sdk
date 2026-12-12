# NilAway has no releases, so this is a commit. It is a tool, never a go.mod
# dependency.
NILAWAY_VERSION := v0.0.0-20261207123437-be94db5d41cc

.PHONY: nilaway

# Findings (exit 3) do not fail it, because NilAway has false positives; a crash
# or an out-of-memory kill does.
nilaway: ## report possible nil panics
	GOBIN=$(CURDIR)/bin go install go.uber.org/nilaway/cmd/nilaway@$(NILAWAY_VERSION)
	bin/nilaway -test=false -include-pkgs=$$(go list -m) ./... || [ $$? -eq 3 ]
