.PHONY: annotate evaluate qa review

# Floor-plan annotator (React/Vite). Override the port with: make annotate PORT=5180
PORT ?= 5173

review_react/node_modules:
	cd review_react && npm install

annotate: review_react/node_modules
	@echo "Annotator: http://127.0.0.1:$(PORT)/"
	cd review_react && npm run dev -- --port $(PORT) --open /

# Compare saved ground-truth graphs with model predictions
evaluate: review_react/node_modules
	@echo "Graph evaluation: http://127.0.0.1:$(PORT)/?mode=evaluate"
	cd review_react && npm run dev -- --port $(PORT) --open "/?mode=evaluate"

qa: review_react/node_modules
	cd review_react && npm run dev -- --port $(PORT) --open "/?mode=qa"

review: review_react/node_modules
	cd review_react && npm run dev -- --port $(PORT) --open "/?mode=review"
