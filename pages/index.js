"use client";

import { useState, useEffect } from "react";
import axios from "axios";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ResponsiveContainer,
} from "recharts";

const BACKEND_URL = "http://127.0.0.1:8000";

export default function Home() {
  const [stockSymbol, setStockSymbol] = useState("");
  const [isTraining, setIsTraining] = useState(false);
  const [generationData, setGenerationData] = useState([]);
  const [latestGeneration, setLatestGeneration] = useState(0);

  const startTraining = async () => {
    if (!stockSymbol) return alert("Enter a stock symbol");
    try {
      setIsTraining(true);
      await axios.post(`${BACKEND_URL}/api/train`, { symbol: stockSymbol });
    } catch (e) {
      console.error(e);
      setIsTraining(false);
    }
  };

  useEffect(() => {
    let interval;
    if (isTraining) {
      interval = setInterval(async () => {
        try {
          const res = await axios.get(`${BACKEND_URL}/api/stats`);
          setGenerationData(res.data.generations || []);
          setLatestGeneration(res.data.latestGeneration || 0);
        } catch (e) {
          console.error(e);
        }
      }, 1000);
    }
    return () => clearInterval(interval);
  }, [isTraining]);

  return (
    <div className="min-h-screen p-8 bg-gray-900 text-white flex flex-col items-center">
      <h1 className="text-3xl font-bold mb-6">Stock Bot Dashboard</h1>

      <div className="flex gap-2 mb-6">
        <input
          type="text"
          value={stockSymbol}
          onChange={(e) => setStockSymbol(e.target.value.toUpperCase())}
          placeholder="Enter stock symbol e.g. RELIANCE.NS"
          className="p-2 rounded text-black"
        />
        <button
          onClick={startTraining}
          className="bg-blue-600 px-4 py-2 rounded hover:bg-blue-700"
        >
          {isTraining ? "Training..." : "Train"}
        </button>
      </div>

      <div className="w-full max-w-3xl h-96 bg-gray-800 p-4 rounded">
        <h2 className="mb-2">
          Performance over Generations (Latest: {latestGeneration})
        </h2>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={generationData}>
            <CartesianGrid stroke="#444" strokeDasharray="3 3" />
            <XAxis dataKey="generation" />
            <YAxis />
            <Tooltip />
            <Line type="monotone" dataKey="bestFitness" stroke="#82ca9d" />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
