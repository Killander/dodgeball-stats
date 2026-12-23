import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { StatsPage } from "./pages/StatsPage";
import { FilmRoomPage } from "./pages/FilmRoomPage";
import { AnnotatePage } from "./pages/AnnotatePage";
import { PlayersPage } from "./pages/PlayersPage";

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Navigate to="/stats" replace />} />
          <Route path="stats/*" element={<StatsPage />} />
          <Route path="film" element={<FilmRoomPage />} />
          <Route path="annotate" element={<AnnotatePage />} />
          <Route path="players" element={<Navigate to="/stats/players" replace />} />
          <Route path="players/:playerId" element={<PlayersPage />} />
          <Route path="*" element={<Navigate to="/stats" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
