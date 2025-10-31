// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Mesh.h"
#include <fstream>
#include <random>

namespace miniapp {

  box3d Mesh::bounds()
  {
    box3d bb;
    for (auto v : vertices)
      bb.extend(v);
    return bb;
  }

  Mesh generateTessellatedQuad(int res,
                              vec3d dx,
                              vec3d dy,
                              vec3d dz,
                              double scale)
  {
    std::random_device rd;
    std::mt19937 gen(rd()); 
    std::uniform_real_distribution<> rng(-.5/res,+.5/res);
    Mesh mesh;
    for (int iy=0;iy<=res;iy++)
      for (int ix=0;ix<=res;ix++) {
        double x = -1.+2.*ix/res;
        double y = -1.+2.*iy/res;
        double z = rng(gen);
        mesh.vertices.push_back(scale*x*dx+scale*y*dy+scale*z*dz);
      }
    
    for (int iy=0;iy<res;iy++)
      for (int ix=0;ix<res;ix++) {
        int i00=(ix+0)+(iy+0)*(res+1);
        int i01=(ix+1)+(iy+0)*(res+1);
        int i10=(ix+0)+(iy+1)*(res+1);
        int i11=(ix+1)+(iy+1)*(res+1);
        mesh.indices.push_back({i00,i01,i11});
        mesh.indices.push_back({i00,i11,i10});
      }
    return mesh;
  }

  vec3d Mesh::center()
  { return bounds().center(); }

  void Mesh::load(const std::string &fileName)
  {
    const std::string ext = extensionOf(fileName);
    if (ext == ".obj")
      load_obj(fileName);
    else if (ext == ".binmesh")
      load_binmesh(fileName);
    else if (ext == ".stl")
      load_stl(fileName);
    else if (ext == ".facet")
      load_facet_file(fileName);
    else
      throw std::runtime_error("un-recognized or un-supported file extension '"+ext+"'");
  }
  
  void Mesh::load_binmesh(const std::string &fileName)
  {
    vertices.clear();
    indices.clear();
    
    std::ifstream in(fileName.c_str(),std::ios::binary);

    size_t numVertices;
    in.read((char*)&numVertices,sizeof(numVertices));
    std::vector<vec3f> floatVertices;
    floatVertices.resize(numVertices);
    in.read((char*)floatVertices.data(),numVertices*sizeof(floatVertices[0]));
    for (auto v : floatVertices)
      vertices.push_back(vec3d(v));
    
    size_t numIndices;
    in.read((char*)&numIndices,sizeof(numIndices));
    indices.resize(numIndices);
    in.read((char*)indices.data(),numIndices*sizeof(indices[0]));
  }
  
  void Mesh::translate(vec3d delta)
  {
    for (auto &v : vertices)
      v = v + delta;
  }
  
  void Mesh::upload(vec3d *&d_vertices,
                    vec3i *&d_indices)
  {
    cudaMalloc((void **)&d_vertices,vertices.size()*sizeof(*d_vertices));
    cudaMemcpy(d_vertices,vertices.data(),vertices.size()*sizeof(*d_vertices),
               cudaMemcpyDefault);
    cudaMalloc((void **)&d_indices,indices.size()*sizeof(*d_indices));
    cudaMemcpy(d_indices,indices.data(),indices.size()*sizeof(*d_indices),
               cudaMemcpyDefault);
  }


  void Mesh::load_stl(const std::string& filename)
  {
    std::ifstream file(filename, std::ios::binary);
    if (!file)
    {
      throw std::runtime_error("Could not open STL file: " + filename);
    }

    // Skip 80-byte header
    char header[80];
    file.read(header, 80);

    // Read number of triangles
    int numTriangles = 0;
    file.read((char*)&numTriangles, sizeof(int));

    vertices.reserve(numTriangles * 3);
    indices.reserve(numTriangles);

    for (int i = 0; i < numTriangles; ++i)
    {
      float v[4][3];  // normal + 3 vertices
      unsigned short attribute;

      // Read normal and 3 vertices, discard normal
      file.read((char*)v, 4 * 3 * sizeof(float));

      // Read attribute byte count (unused)
      file.read((char*)&attribute, sizeof(unsigned short));

      // Add vertices
      int baseIndex = static_cast<int>(vertices.size());
      vertices.push_back(vec3d(v[1][0], v[1][1], v[1][2]));
      vertices.push_back(vec3d(v[2][0], v[2][1], v[2][2]));
      vertices.push_back(vec3d(v[3][0], v[3][1], v[3][2]));

      // Add triangle indices
      indices.push_back(vec3i(baseIndex, baseIndex + 1, baseIndex + 2));
    }
  }
  
  void Mesh::load_facet_file(const std::string& filename)
  {
    vertices.clear();

    std::ifstream in(filename);
    if (!in)
    {
      throw std::runtime_error("Could not open facet file: " + filename);
    }

    std::string line;

    // Discard first line (string)
    std::getline(in, line);

    // Read second line (number of parts)
    int numParts = 0;
    std::getline(in, line);
    numParts = std::stoi(line);
    if (numParts != 1)
      throw std::runtime_error("Only single-object facet files are supported");

    // Discard third line (string)
    std::getline(in, line);

    // Discard fourth line (int, unused, expected to be zero)
    std::getline(in, line);

    // Read fifth line (number of vertices)
    int numVertices = 0;
    std::getline(in, line);
    numVertices = std::stoi(line);

    // Read numVertices lines, each with three doubles
    for (int i = 0; i < numVertices; ++i)
    {
      double x, y, z;
      in >> x >> y >> z;
      vertices.push_back(vec3d(x, y, z));
    }
    // Read once more to burn off the newline after the last vertex
    std::getline(in, line);

    // Read number of subparts (expected to be 1 for these purposes)
    int numSubparts = 0;
    std::getline(in, line);
    numSubparts = std::stoi(line);
    if (numSubparts != 1)
      throw std::runtime_error("Only single-subpart facet files are supported");

    // Discard subpart description (string)
    std::getline(in, line);

    // Read number of facets
    int numFacets = 0;
    std::getline(in, line);
    numFacets = std::stoi(line);

    indices.clear();
    // Read each facet's vertex connectivity
    for (int i = 0; i < numFacets; ++i)
    {
      int i0, i1, i2, attrib1, attrib2;
      in >> i0 >> i1 >> i2 >> attrib1 >> attrib2;
      // Convert from 1-based to 0-based indexing
      indices.push_back(vec3i(i0 - 1, i1 - 1, i2 - 1));
    }

    if (!in)
      throw std::runtime_error("Error reading facet file: " + filename);

    std::cout << "Done reading " << filename << std::endl;
  }

}
