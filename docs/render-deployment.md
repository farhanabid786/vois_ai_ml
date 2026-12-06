# Deploy the API to Render and dashboard to Vercel

The repository is configured for a free Render FastAPI service and a Vercel static frontend. The trained model and metrics are checked in because Render's free service does not keep generated files across rebuilds.

## Deploy

1. In Render, create a Blueprint from this repository and deploy the `aqua-water-quality-api` service from `render.yaml`.
2. Confirm the API is live at `https://aqua-water-quality-api.onrender.com/health`. If Render assigned a different hostname, use that hostname in the next step.
3. In Vercel, import the same repository and set **Root Directory** to `frontend`. `frontend/vercel.json` supplies the build and SPA rewrite settings.
4. The frontend defaults to the Render URL below in production. Add or change this Vercel environment variable only if your service has a different hostname:

   ```text
   VITE_API_URL=https://aqua-water-quality-api.onrender.com
   ```

5. Deploy the Vercel site. The Render configuration allows Vercel-hosted origins. If you use a custom frontend domain, add its exact origin to the Render `CORS_ORIGINS` environment variable, separated by commas.
6. Open the Vercel URL, run a sample prediction, and check the Render API root, `/health` and `/docs`. The root route returns service status and links to the API endpoints.

## Free-tier behavior

The Render free web service can spin down while idle, so the first request after a quiet period may take longer. Its filesystem is ephemeral; the model and metrics are bundled in the repository to survive restarts. This is suitable for a student demonstration, not for water-safety decisions.

The dashboard calls the API over HTTPS and is responsive on mobile. Native mobile clients can call the JSON API without browser CORS. Predictions are educational estimates, not laboratory results or safety certification.
