import { Route, Routes } from 'react-router-dom';
import Layout from './components/Layout';
import Home from './pages/Home';
import Overview from './pages/Overview';
import Analytics from './pages/Analytics';
import MapPage from './pages/MapPage';
import Simulation from './pages/Simulation';
import Recommendations from './pages/Recommendations';
import Evaluation from './pages/Evaluation';
import Report from './pages/Report';
import Admin from './pages/Admin';
import Collect from './pages/Collect';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="overview" element={<Overview />} />
        <Route path="analytics" element={<Analytics />} />
        <Route path="map" element={<MapPage />} />
        <Route path="simulation" element={<Simulation />} />
        <Route path="recommendations" element={<Recommendations />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="report" element={<Report />} />
        <Route path="admin" element={<Admin />} />
        <Route path="collect/:survey" element={<Collect />} />
        <Route path="*" element={<Home />} />
      </Route>
    </Routes>
  );
}
