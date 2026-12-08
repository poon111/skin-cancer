import React from 'react';
import ReactDOM from 'react-dom/client';
import { HashRouter } from 'react-router-dom';
import 'leaflet/dist/leaflet.css';
import './index.css';
import App from './App';
import { DataProvider } from './services/DataContext';

const startRoute = (window as unknown as { __VST_ROUTE__?: string }).__VST_ROUTE__;
if (startRoute && !window.location.hash) window.location.hash = `#/${startRoute}`;

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <HashRouter>
      <DataProvider>
        <App />
      </DataProvider>
    </HashRouter>
  </React.StrictMode>,
);
